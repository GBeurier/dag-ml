# Native Methods models in a persistent Octave DAG controller

The Octave controller translates the existing native DAG process protocol into
`n4m.RolePipeline`. DAG-ML owns HPO, folds, nested OOF, selection, signing and
replay; the public Methods ABI owns recipes, fitted states and numerical work.
This adapter accepts already materialized numeric projections. Raw N-D encoders
and licensed MATLAB are outside this qualification.

The implementation is authored; native Octave qualification remains pending
until a real Octave 7.1+ executable with native `jsondecode`/`jsonencode` and
compiled MEX are available. The adapter checks these capabilities at startup. No mock can close
this gate.

## Controller and artifact contract

`controller:methods.octave.regression` version `1.0.0` produces RAW artifacts
with plugin `dagml.methods.octave.regression`, version `1.0.0`. Archive V2 accepts
this exact plugin and owner pair. The closed wrapper retains precisely
`schema`, `node_id`, `params_fingerprint`, `target_names`, `steps`,
`feature_names` and `states`; its schema is `dagml.methods.regression.v1`.
A declared classification adds `class_labels` under
`dagml.methods.classification.v1` (see [Classification](#classification)).
The content-addressed URI, size, owner and SHA-256 bind the original UTF-8 bytes.
DAG-ML revalidates the complete ordered recipe against the effective plan before
callbacks. Methods imports each opaque N4ME state and validates compatibility.

The adapter uses Octave's `jsondecode(..., 'makeValidName', false)` to retain
keys containing `:` and `.`. Cell arrays retain singleton JSON arrays; nested
numeric state arrays are split at their JSON boundaries before decoding.
The lineage seed comes from the exact native JSON token, preserving the entire
u64 range without converting it through a double. See the
[Octave JSON documentation](https://docs.octave.org/latest/JSON-data-encoding_002fdecoding.html).

### Exact numeric inputs

Octave 10.3 `jsondecode` is not correctly rounded for long decimals. On an
archived 100 x 50 spectral matrix it moved 592 of 5,000 values by one ulp, so
decimal JSON is not an exact transport for fitted inputs. `prepare_octave`
therefore writes each source matrix and the target values as a sidecar of
row-major little-endian binary64 next to `config.json`. The config references it
in place of the inline array:

```json
"rows": {"encoding": "binary64-le-row-major", "file": "source-0.f64",
         "shape": [100, 50], "sha256": "<SHA-256 of the sidecar bytes>"}
```

Targets use the same object under `targets.values`, with `targets.f64`. The
adapter accepts only these four keys and that encoding. It requires a bare file
name in the config directory, the declared shape, the byte length, the SHA-256,
finite values and a little-endian host. Otherwise it refuses at startup. Inline
JSON arrays remain accepted for existing configs, but they inherit the
`jsondecode` rounding. Task-frame OOF `prediction_inputs` still arrive as JSON
and are not covered by this transport.

Each lifecycle `fit` record carries `x_sha256` and `y_sha256`. Each `FIT_CV`,
`REFIT` and `PREDICT` record carries `x_sha256`. Every digest is the SHA-256 of
the effective matrix in row-major little-endian binary64, in the record's
sample order. This lets callers check bitwise that a fit or a target-free replay
used the archived inputs.

### Transform output as a DAG data output

The post-transform features of a recipe such as `[transform, ..., regressor]`
are a typed DAG data output of the model node. The
[initial full-refit contract](contracts/initial-full-refit-v1.md#terminal-data-outputs)
defines it.

1. Declare the port in the DSL model step:
   `"data_output_ports": [{"name": "x_transformed", "representation": "tabular_numeric"}]`.
2. Prepare the worker with `prepare_octave(..., data_output_port="x_transformed")`.
   The manifest then implements a `data` output port of that name. The default
   manifest is unchanged and the plan refuses the step without the port.
3. In REFIT and PREDICT, the DAG sends `terminal_data_outputs` when the
   capture or replay selects the port. A prediction-only replay sends no
   request and can run on a worker prepared without the port. The adapter
   calls Methods `RolePipeline.transform` on the same fitted or hydrated state
   that produces the predictions. It keeps the matrix in the worker and returns
   a `data` handle in `NodeResult.outputs`. FIT_CV and meta-model tasks never
   expose it.
4. `execute_phase_in_process(..., package_id=...)` and
   `replay_initial_full_refit_in_process(...)` return `data_outputs`: the typed
   output (node, port, phase, representation, ordered `sample_ids`) with its
   handle. A cold replay selects the output by its package `output_id`.
5. `OctaveWorker.data_output(typed)` sends a `data_output` export frame. The
   adapter writes the buffer as an exact binary64 sidecar `data-<handle>.f64`
   with its SHA-256. The host refuses it unless node, port, phase and row
   `sample_ids` equal the DAG typed output, then decodes the values bit for
   bit. `OctaveWorker.release_data(handle)` frees the buffer; closing the
   worker frees the rest.

The adapter does no numerical work, and the DAG neither reads nor stores the
values. Prediction-only DSLs, manifests, NodeResults and packages are unchanged.

#### Spectral axis of the transform output

For one spectral source, `prepare_octave(..., feature_axis={"values": axis,
"unit": unit, "fit_input": flag})` declares the coordinate of each source column
and its unit. The axis travels as an exact binary64 sidecar, and every key is
required. With `fit_input` true, a calibration worker passes the axis to Methods
as the named `axis` fit input. A replay worker must set it false because replay
never fits. The view must select every source column in order.

The typed output then carries the axis and unit that Methods states. The adapter
reads them from each fitted or hydrated transform step through the Methods
binding (`RolePipeline.stepsInfo` and `RolePipeline.stepFitResult`, which reads
the step's own exported state). It does not infer them from the output width.

- A step whose method takes the `axis` fit input (`stepsInfo` `axis_input` is not
  `none`) must publish `fit_axis` and `fit_axis_columns`. The fit axis must equal the
  current input axis bit for bit, or the adapter refuses.
- The unit of that fit axis must be proven. Either the state publishes
  `fit_axis_unit`, which must equal the current unit, or the state was fitted by this
  controller, which passed the axis with its declared unit to the fit. A state restored
  from an artifact has no such calibration unit: the `dagml.methods.regression.v1`
  wrapper and the Methods state do not record one. So a restored step whose fit axis
  has no owner unit is refused, whatever unit the replay declares. Today this applies
  to the resampler and the splice correction, whose typed cold output is refused; the
  unit conversion states its units and replays typed. Their untyped replay is unchanged.
- If the fitted state publishes `axis`, that becomes the output axis (basis
  `owner_fit_result`). Its unit is `axis_unit` when published and the input unit
  otherwise.
- A step that Methods declares column aligned and that keeps the width keeps the
  input axis (basis `column_aligned`).
- Any other step is refused. Examples: a discretizer, or a library from before
  the coordinate contract, such as a resampler without a fit result or a unit
  conversion with `axis` but no `fit_axis`. Without `feature_axis`, such an output
  stays a plain typed matrix with no axis.

The `data_output` export then adds an `axis` binary64 sidecar
(`data-<handle>-axis.f64`, shape `[1, columns]`, SHA-256), `axis_unit` and the
per-step `axis_steps` (`step`, `method_id`, `basis`, `fit_axis_verified`, true when
the fit axis bits and unit were both verified).
`OctaveWorker.data_output` refuses a record whose axis presence differs from the
worker declaration. The lifecycle audit adds `axis_sha256` to the fit record and
`axis_sha256` and `axis_unit` to each retained output. A binding without
`RolePipeline.stepFitResult` is refused at startup when `feature_axis` is
declared, and one without the `stepsInfo` `axis_input` field is refused when it
labels an output. `stepFitResult` reads transformer and selector states only,
never the terminal learner's, and exports no training rows.

Carrying the calibration unit of a restored resampler or splice would need a new
record: either a Methods unit parameter published as `fit_axis_unit` (a Methods
owner change) or a wrapper version that stores the calibration unit and refuses
another one at hydrate. Neither exists, so the adapter refuses instead of taking
the unit from the replay request.

A transform-only recipe, with no terminal learner, is still refused: Methods
requires a `RolePipeline` to end with a regressor or classifier. Lifting that
limit is a Methods owner change.

### Classification

Without a declaration the adapter accepts regressors only. `prepare_octave(...,
classification={"class_labels": [...], "prediction_ports": [...]})` declares a
classification of one target:

- `class_labels` is the ordered vocabulary: class id `i` names
  `class_labels[i]`. Targets are one column of those integral class ids, as
  explicit training labels; the adapter refuses any other value and never
  re-encodes them.
- The terminal Methods step must be a classifier (`stepsInfo` role). It fits on
  the class ids passed as the `labels` fit input, and its fitted or imported
  `classes()` must be exactly `0..k-1`.
- The scored `oof` port carries the `predictLabels` class ids with the target
  name. Each declared auxiliary port, `probabilities` (`predictProba`) or
  `decision_scores` (`decisionFunction`), carries `k` Methods columns named
  `<target>:<label>` in vocabulary order, with an explicit `producer_port`.
  The DSL model step declares the same ports in `prediction_output_ports`;
  the DAG core checks that each auxiliary block repeats the partition, fold and
  ordered sample IDs of one `oof` block. A method without the capability is
  refused by Methods; DAG-ML holds no method table.
- The RAW wrapper is `dagml.methods.classification.v1`: the regression fields
  plus the ordered `class_labels`. Hydration requires them to equal the
  declared vocabulary, so another order is refused.

The controller and plugin IDs keep their historical `regression` names; the
manifest declares one prediction port, under which the core accepts the
classification ports. Two gaps remain explicit:

- An initial full-refit package can replay only `output:<node>:oof`: replay
  validation requires an output's target names to equal the cohort's, so the
  `k`-wide auxiliary ports are read from the cold PREDICT node results, which
  the DAG core normalizes but the replay outcome fingerprint does not cover.
- Archive V2 accepts `dagml.methods.regression.v1` wrappers only and refuses
  the classification wrapper.

The R SDK controller (`nirs4all_dag_role_adapter(..., classification = ...)`)
implements the same contract.

### Training sample augmentation

An `N4mRolePipeline` operator can declare Methods augmenters that add rows to
the fitting rows of `FIT_CV` and `REFIT`:

```json
{"type": "N4mRolePipeline",
 "steps": [{"methodId": "models.pls.pls_regression", "params": {"n_components": 2}}],
 "sample_augmentations": [
   {"methodId": "augmentation.wavelength.wavelength_shift",
    "params": {"shift_lo": -2, "shift_hi": 5, "seed": 107},
    "variation_scope": "batch", "count": 1, "selection": "all", "axis": true}]}
```

Pass the same operator to the DSL model step and to `prepare_octave`, so the
plan and the package record the declaration. Every key is required, and the
only optional key is `targets` (see [Supervised mixtures](#supervised-mixtures)).
The adapter checks each declaration at startup.

- **Seed.** `params.seed` is required: the controller derives no seed from the
  DAG seed. Parameters keep their exact JSON numbers.
- **Variation scope.** `batch` makes one draw over all fitting rows with the
  seed. `sample` augments the zero-based row `i` alone with `seed + i`. This is
  the per-row recipe of the Python and R SDKs.
- **Count and selection.** Only `count` 1 and `selection` `"all"` are supported.
- **Axis.** `axis` states whether the augmenter receives the declared
  `feature_axis` values. That axis must be in `nm`, as in the R SDK; no unit is
  converted.

Methods checks the method, its parameters and its fit inputs. It refuses a
missing required axis, an axis the method does not use and, without
`targets: "mixed"`, an augmenter that needs targets (Mixup, LocalMixup).

The controller runs each augmenter on the fitting rows of the task through the
public `n4m.procedure` binding. In `FIT_CV` these are the fold training rows.
In `REFIT` they are the full training rows. Rows generated by an earlier
declaration are never augmented again. The controller then works as follows:

- It appends one generated row per fitting row after the fitting rows.
- It names each generated row `<origin>::augmentation:<k>`, where `k` is the
  one-based declaration index.
- Each generated row inherits its origin's targets.
- The learner is fitted on the fitting rows followed by the generated rows.
- Validation rows, predictions, PREDICT and data outputs never include
  generated rows.

Augmentation is refused for a meta-model fed by OOF predictions and for
weighted fits.

The lifecycle audit records one `augment` entry per declaration and fit:

| Field | Content |
| --- | --- |
| `sample_ids` | Origin IDs |
| `phase`, `fold_id`, `step` | Where the declaration ran |
| `method_id`, `variation_scope` | The declared augmenter and its scope |
| `declaration` | The exact declaration JSON |
| `seeds` | One seed per row |
| `generated_sample_ids` | IDs of the generated rows |
| `x_sha256` | Digest of the augmenter input |
| `axis_sha256`, `axis_unit` | The axis, when one is passed |
| `generated` | Exact binary64 sidecar of the generated rows (`augment-<n>.f64`, with shape and SHA-256) |

The following `fit` entry covers the fitting rows and then the generated rows.
Its `x_sha256` and `y_sha256` let a caller check bit for bit what the learner
received.

Generated rows stay inside the controller. DAG-ML and DMD do not register
them, unlike rows of an `include_augmented` view. Their IDs are local to this
controller: the Python SDK uses `sample:<index>` instead. Compare generated
rows by origin, not by generated ID.

(supervised-mixtures)=
#### Supervised mixtures

`"targets": "mixed"` declares a supervised two-parent Methods mixture, such as
`augmentation.mixup.mixup` or `augmentation.mixup.local_mixup`:

```json
{"methodId": "augmentation.mixup.mixup", "params": {"alpha": 0.65, "seed": 107},
 "variation_scope": "batch", "count": 1, "selection": "all", "axis": false,
 "targets": "mixed"}
```

`"targets": "inherited"` is the default single-parent profile above. The mixed
profile is the one measured against the Python SDK and n4m C++:

- It must be the only declaration of its operator, with `variation_scope`
  `batch`, `count` 1, `selection` `"all"`, `axis` false and an explicit seed.
  The controller adds `return_lineage: true`, so `params` must not declare it.
- It runs in `REFIT` only. A `FIT_CV` task is refused before any draw or fit:
  fold-local mixtures need a scheduler that proves both parents belong to every
  fit that sees a mixed row, and no such multi-origin scheduler exists.
- It refuses a declared classification: mixed class ids are not class ids.
- Methods refuses a method that takes no targets or no lineage request, and
  invalid parameters.

The controller makes one `n4m.procedure(method, X, params, [], Y)` call over
the full training rows and their targets. Methods returns the mixed rows `X`,
the mixed targets `Y`, the zero-based `partner_indices` and the
`primary_weights`; the controller recomputes none of them. Generated row `i`
is named `<origin>::augmentation:1`. Its primary parent is training row `i`,
with the primary weight. Its second parent is the partner row, with weight
`1 - weight`. Global Mixup can draw a row as its own partner; that row keeps
both parent IDs, which are equal. The learner is fitted on the training rows
followed by the mixed rows, with the training targets followed by the mixed
targets; a mixed row never inherits its origin's target. PREDICT, validation
rows, predictions and data outputs never include generated rows, as above.

The `augment` audit entry adds `targets` (`"mixed"`), `y_sha256` (the targets
passed to Methods), `partner_indices`, `partner_sample_ids` and two more exact
binary64 sidecars, `generated_targets` and `primary_weights`. The following
`fit` entry's `y_sha256` covers the training targets followed by the mixed
targets. Mixed rows, like other generated rows, are not registered with DAG-ML
or DMD.

Current numeric rows and OOF columns are joined by sample ID in the same ordered
namespace sequence as the R controller. Excluded fitting rows, DAG views that
include augmented rows, nonuniform influence, custom losses, residuals and
generated views require a specialized controller and are refused here. PREDICT checks current ordered
features, parameters, recipe and artifact owner before numerical work. A replay
adapter receives no targets and disables fitting. Hydrated states close on
release, worker close, EOF and failure cleanup.

### Methods splitter folds

`examples/adapters/octave_methods_fold_set.m` runs one Methods splitter through
the public `n4m.procedure` binding and writes its folds as a DAG-ML FoldSet.
Methods owns the split arithmetic and the fold order; DAG-ML validates and
schedules the folds. The adapter maps the returned zero-based row indices to
sample IDs and nothing else.

- The request carries the splitter's live libn4m manifest entry (the Octave
  package exports no manifest). The entry must declare the `splitter` role.
  Parameter names and types come from it: unknown names are refused, and doubles
  and integers travel as their IEEE-754 bits. `y` and `groups` are passed only
  when the entry declares them; a `required` input must be supplied. X and Y are
  SHA-256-bound binary64 sidecars, and a non-finite value is refused before
  Methods runs (the GNU Octave splitter call accepts NaN).
- Group labels reach Methods as first-seen integer codes. The FoldSet keeps the
  labels in `sample_groups`, so DAG-ML refuses a fold that puts one group on both
  sides.
- Methods fold `i` becomes FoldSet fold `n4m.fold.<i>`, with train and
  validation IDs in native order. When a sample is not validated exactly once,
  for example a single train/test split, the FoldSet uses `partition_mode`
  `resampled`.

Put the FoldSet in the DSL `split_invocation` (`params.kind` `precomputed`).
With two or more folds, `dagml.cvRefitPredict` runs FIT_CV, SELECT, REFIT and
PREDICT. A single resampled fold cannot be cross-validated, because SELECT needs
a cross-fold average. Use `dagml.fitCv` instead (CLI `run-process-dsl-fit-cv`).
It runs FIT_CV only, on exactly one concrete pipeline variant, and returns the
effective plan, node results, validation prediction blocks and per-fold scores.
It never selects, refits or averages, so the retained fold scores one fixed
learner and ranks nothing. Then capture the REFIT on the fold's train rows with
`dagml.initialFullRefit` and predict held-out rows with
`dagml.predictInitialFullRefit`. The REFIT envelope must attest exactly those
train rows, because its training sample IDs must order the whole attested
training universe.

## Prepare and execute

Build the public Methods RolePipeline MEX as documented by
`nirs4all-methods/bindings/matlab`. For this qualification use the public
`nirs4all-methods==1.2.1` runtime, ABI `2.14`, and matching released headers.
Current development headers may advertise a newer ABI and must not be mixed
with that released library. Set `DAG_ML_OCTAVE_METHODS_PATH` to the binding root;
set `DAG_ML_OCTAVE_MEX_PATH` only when its MEX package lives in another root.

Use the unchanged capture generated by
`scripts/smoke_wasm_multimodal_methods_hpo.mjs`, already used by the R gate.
It supplies the four projections, native folds, twelve samples, three proposals
and all five fitted recipes. The first recipe uses Ridge with `alpha=0.05`.
The qualification preserves every recorded proposal and compares native scores
and predictions with that captured witness, without another Ridge oracle.

```bash
DAG_ML_OCTAVE_METHODS_PATH=/path/to/nirs4all-methods/bindings/matlab \
python scripts/qualify_multimodal_methods_hpo_octave.py \
  --node-capture /path/to/unchanged-four-source-receipt.json \
  --cli /path/to/current/dag-ml-cli --octave /path/to/octave \
  --workdir /path/to/new-octave-qualification
```

This gate exercises the public native CLI and Python phase APIs, captures five
actual RAW model wrappers, writes/reads a Core `.n4a`, and replays from a fresh
Octave process with no FIT. It also requires refusal of altered trust, phase,
archive bytes, missing/aliased members, same-width feature permutations and
fitting-disabled requests, plus cleanup after an injected prediction failure.
Its receipt records source capture, runtime/MEX origins and hashes, score
comparisons, native lifecycle counts and archive identity.

## Public Python and nirs4all callers

The helper accepts phase API injection so a caller can exercise its own public
facade without moving orchestration or numerical work into Python:

```python
from pathlib import Path
import nirs4all
from scripts.qualify_multimodal_methods_hpo_octave import (
    OCTAVE_MANIFEST, OctaveWorker, check_no_fit_replay,
    prepare_octave, train_from_python_api,
)

trained = train_from_python_api(
    Path("four-source-receipt.json"), Path("/usr/bin/octave"), Path("octave-training"),
    hpo_search=nirs4all.run_host_hpo_search,
    execute_training=nirs4all.execute_training,
)
archive = Path("five-native-models.n4a")
nirs4all.write_portable_predictor_archive_v2(
    archive, archive_id="archive:octave.example", outcome=trained["outcome"],
    package=trained["package"],
)
prepared = prepare_octave(
    Path("/usr/bin/octave"), Path("."), "fresh-replay", trained["heldout"],
    trained["operators"], None,
)
with OctaveWorker(prepared) as worker:
    prediction = nirs4all.replay_portable_predictor_archive_v2(
        archive, trained["replay_request"], trained["replay_envelopes"],
        [OCTAVE_MANIFEST], worker.operator, artifact_callback=worker.artifact,
        outcome_id="outcome:octave.example", run_id="run:octave.example",
    )
    proof = check_no_fit_replay(worker, prepared)
```

Without injected functions the helper uses `dag_ml`'s public phase APIs. SDK
integration tests inject `nirs4all`'s public functions explicitly and use an
installed, isolated Python consumer for archive replay.

## Required gates

After the complete feature has passed both independent reviews, run native
Rust archive/profile regressions, the independent archive validator tests,
and real Octave protocol coverage:

```bash
DAGML_REQUIRE_OCTAVE_ROLES=1 \
NIRS4ALL_OCTAVE_ROLE_NODE_CAPTURE=/path/to/unchanged-four-source-receipt.json \
DAG_ML_OCTAVE=/path/to/octave \
python -m pytest tests/test_octave_methods_role_adapter.py
```

The required mode fails if Octave or the captured fixture is unavailable.
The manual `methods-octave-role-candidate.yml` workflow selects explicit Methods
and SDK source refs, compiles the real MEX against ABI 2.14, and consumes a
captured fixture artifact from the existing WASM candidate workflow. It runs
the matching released Methods role fixture, DAG qualification, and the SDK's
public phase and installed isolated consumer tests, retaining their evidence.
It never publishes packages. The old scalar Octave Ridge oracle remains a
separate gate.
