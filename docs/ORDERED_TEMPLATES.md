---
orphan: true
---

# Ordered template expansion

DAG-ML 0.13 expands `ordered-python-v1` JSON templates into concrete values in
encounter order. An expansion assigns an ordinal to each occurrence, including
duplicate values. Feed expanded recipes into the separate
[pipeline DSL compiler](contracts/pipeline_dsl.schema.json) when you need an
execution graph. This profile works with JSON data and has no access to host
registries, Python objects, or callbacks.

`resolve_presets(template, presets)` replaces each `{"_preset_": name}` by the
definition of that name before the expansion. The keys beside `_preset_` win over
those of the definition, and a definition may use other presets. An unknown name
and a preset that contains itself are refused.

## Request and grammar

The [shared fixture](https://github.com/GBeurier/dag-ml/blob/main/examples/fixtures/ordered_template_python_v1.json)
contains the following fields.

```json
{
  "profile": "ordered-python-v1",
  "template": {
    "z": { "_sample_": { "distribution": "uniform", "from": 0, "to": 1, "num": 2 } },
    "a": { "_or_": ["x", "y"] }
  },
  "seed": 42,
  "entropy": 17
}
```

In raw JSON, `seed` is optional or null, or an unsigned 64-bit integer.
`entropy` is a required unsigned 64-bit integer. Scalars are literals.
Ordinary arrays and mappings combine their children's variants as a
Cartesian product, with the rightmost child varying fastest. A singleton
array around a generator that returns lists passes those lists through.

| Keyword | Specification and behavior |
|---|---|
| `_or_` | Array of alternatives, expanded and concatenated in order. With `pick` or `arrange`, combine distinct alternative positions, then expand the selected children. In a mapping with sibling fields, choices must expand to mappings and are merged over the base fields. |
| `_range_` | `[from, to]`, `[from, to, step]`, or `{from, to, step?}`. The default step is 1, and the end is inclusive when reached. Negative steps descend. Zero step is refused. |
| `_log_range_` | `[from, to, num]` or `{from, to, num?, base?}`. Bounds must be positive. The default `num` and `base` are 10, and `base` must be positive and different from 1. A non-positive integer `num` yields no values. |
| `_grid_` | Mapping of axes to values. Take the product in key order. Mapping entries within an axis array can expand. |
| `_zip_` | Mapping of axes to values. Pair by position and stop at the shortest axis. Axis arrays contain literal entries, and a mapping supplied as an axis can expand. |
| `_chain_` | Concatenate an array of child expansions in order. |
| `_cartesian_` | Take the product of an array of stages. An optional `pick` or `arrange` selects from the resulting pipelines. |
| `_sample_` | Mapping with `distribution` and a non-negative integer `num` (default 10). Supported distributions are `uniform` (default, `from` 0, `to` 1), `log_uniform` (positive `from` and `to`, defaults 0.001 and 1), `normal` or `gaussian` (`mean` 0, `std` 1, with non-negative `std`), and `choice` (draw with replacement from literal `values`). Missing or empty choice values yield no draws. |

`pick` combines positions and `arrange` permutes positions. Sizes are
non-negative integers or inclusive ranges `[min, max]`. `arrange` takes
precedence for `_or_`, and `pick` takes precedence for `_cartesian_`. An
`_or_` with a primary selection can also use `then_pick` or `then_arrange`
to select groups from its first result.

`_mutex_`, `_requires_`, and `_exclude_` take arrays of groups and filter
list variants before sampling. A mutex forbids all members together, a requires
group requires the remaining members when its first member is present, and an
exclusion removes an exact member set. Constraint equality treats `1`,
`1.0`, and `true` as equal, while outputs retain their types.

The profile recognizes `_tags_` and `_metadata_` as modifiers on generator
nodes. It also recognizes class parameters supplied by sibling sweeps in
`class`, `model`, or `y_processing` forms, including scalar sweeps named by
`param`. A `_grid_` or `_zip_` beside an operator with fixed `params` is
returned unchanged, except in a recipe (see below). In `auto_transfer_preproc`, `preprocessing_spec` remains deferred
to the transfer search. For ordinary JSON, omit the optional envelope field
`constraint_key`. It allows a host projection to name a comparison field for
constraint membership while retaining the original output value.

`unmatched_constraint_members` gives one text for each generator with a constraint
member that matches none of its choices, with the possible members. A training
request records them in `dsl_survivors.warnings`.

## Recipes

`OrderedTemplate::compile_recipe` expands the recipe of a run, and a training
request uses it. It differs from the plain expansion in two cases:

- A `_grid_` or `_zip_` beside an operator with fixed `params` sweeps over them. A
  swept value replaces a fixed value of the same name.
- A `_chain_` with `count` keeps its first choices under the seed of the run. Only
  its own `_seed_` makes it a random draw.

`draws_unseeded` tells whether a random generator has no seed. A training recipe
then needs `generation.entropy`.

`recipe_keywords` gives the words of the recipe language, each with its place, its
status and a short text.

## Sampling and replay

- A positive `count` caps one generator. Null, missing, zero, and negative
  counts leave it uncapped. `_sample_` keeps the first draws up to the cap.
  Other capped generators sample positions without replacement, except an
  unseeded `_chain_`, which keeps its prefix.
- `_weights_` affects a simple `_or_` only when a positive cap triggers a
  draw. Supply one finite non-negative weight per expanded position after
  filtering. Draws are without replacement, and the remaining positions
  become equiprobable when their total weight reaches zero. Weight and
  selection modifiers cannot be combined, even when no draw would occur.
- A node restarts the seeded Python-compatible random stream. A local
  `_seed_` integer overrides the request seed, using its magnitude for
  negative integers. A null local seed explicitly requests an unseeded
  stream. Unseeded draws derive independent streams from the request entropy
  in encounter order.
- Integer ranges and literal samples retain their types. Computed floating
  values are rounded to 12 significant digits, except a one-value log range
  returns its unrounded start. Platform math can still differ at a rounding
  boundary. Non-finite generated values are refused.

The page returns `profile`, `seed`, effective `entropy`, a `fingerprint`,
`total_count`, and `variants` with absolute `index`, `value`, and ordered
`choices`. The fingerprint identifies the ordered request and effective
entropy. Entropy is reported as zero when no node uses it. Choice records are
shallow `{keyword: emitted_value}` entries, so a wrapping generator records
the value it emitted. Python also exposes `count_template` for the exact
survivor count, and `estimate_template` for a pre-constraint estimate with
count caps. The optional Python reservoir draw over whole-template ordinals
uses `OrderedTemplate.reservoir_seed` as its replay receipt.

Raw input rejects duplicate keys, invalid UTF-8 or JSON, unknown envelope
fields, and unsupported profiles. Integer tokens must fit the signed or
unsigned 64-bit range. Invalid active generator arguments and cardinality
overflow produce errors. Unknown template keys are ordinary mapping fields.

## Run the same page in each host

Run from the repository root with the corresponding DAG-ML 0.13 binding.
These commands return ordinals 1 and 2, with `{z: 0.639426798458, a: "y"}`
followed by `{z: 0.0250107552227, a: "x"}`.

**CLI**

```bash
dag-ml-cli expand-template --input examples/fixtures/ordered_template_python_v1.json --start 1 --stop 3
```

**Python**

```python
import json
from pathlib import Path
from dag_ml import expand_template

request = json.loads(Path("examples/fixtures/ordered_template_python_v1.json").read_text(encoding="utf-8"))
page = expand_template(**request, start=1, stop=3)
```

**R**

```r
request <- paste(readLines("examples/fixtures/ordered_template_python_v1.json", encoding = "UTF-8"), collapse = "\n")
page_json <- dagml::dagml_expand_template(request, start = 1L, stop = 3L)
```

**Node.js** (ES module with the `dag-ml-wasm` web package)

```js
import { readFileSync } from "node:fs";
import { expandTemplate, initSync } from "dag-ml-wasm";

initSync({ module: readFileSync(new URL(import.meta.resolve("dag-ml-wasm/dag_ml_wasm_bg.wasm"))) });
const request = readFileSync("examples/fixtures/ordered_template_python_v1.json", "utf8");
const pageJson = expandTemplate(request, 1, 3);
```

**MATLAB/Octave** (POSIX shell)

```matlab
addpath('bindings/matlab');
request = fileread('examples/fixtures/ordered_template_python_v1.json');
pageJSON = dagml.expandTemplate(request, 'start', 1, 'stop', 3);
```

Pages use a zero-based inclusive start and an exclusive stop. The stop
defaults to the total count and is clipped there. A reversed interval is
refused. Start and stop fit the target's unsigned index width, up to
`2^64 - 1` on 64-bit native builds or `2^32 - 1` in WASM. Numeric generators
also require their uncapped length to fit the target's signed index width.
Python integers and native CLI decimal arguments preserve full-width ordinals.
R numeric bounds are safe through `2^53 - 1`. Use decimal text beyond that.
MATLAB and Octave also accept exact integer scalars and decimal text. R, Node,
and MATLAB/Octave return JSON text. Keep that text for exact large integers
and key order, or choose a decoder that preserves both.
