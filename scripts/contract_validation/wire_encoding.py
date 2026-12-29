"""Canonical serde-compatible encoding for persisted training fingerprints."""

from __future__ import annotations

import hashlib
import json
import math
from json.encoder import encode_basestring
from typing import Any

from .common import (
    ContractError,
    dagml_tcv1_sha256,
    require,
)
from .paths import (
    W10_CAPABILITY_ORDER,
    W10_NAMESPACE_ORDER,
    W10_PHASE_ORDER,
)


def training_outcome_fingerprint(value: dict[str, Any]) -> str:
    return dagml_tcv1_sha256(
        {key: member for key, member in value.items() if key != "outcome_fingerprint"}
    )


def replay_outcome_fingerprint(value: dict[str, Any]) -> str:
    return training_outcome_fingerprint(value)


def legacy_serde_json_sha256(value: Any) -> str:
    """Reproduce stable_json_fingerprint for values normalized to Rust field order."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Independent serde_json-compatible struct fingerprints.
#
# The ExecutionPlan embeds three "historical serde" fingerprints — graph,
# campaign and controller_manifests — each defined as ``SHA-256`` of
# ``serde_json::to_vec`` of the typed Rust value: compact UTF-8 JSON in Rust
# *struct field order* (structs) and *BTreeMap key order* (maps). Rather than
# trusting the fixture's on-disk key order (a forged reordering would then hash
# identically), we re-serialize from a type-aware normalization that rebuilds
# every struct in its declared field order, sorts every BTreeMap / serde_json
# Value object key, injects the Rust serde defaults for skipped fields, and
# formats floats exactly like serde_json 1.0.150. Node-plan ``params`` are a
# ``BTreeMap<String, Value>`` and hash through the same serializer over their
# recursively key-sorted form. This block is duplicated verbatim in
# ``parity/training/oracle.py`` for oracle independence.
# ---------------------------------------------------------------------------

_MISSING = object()


def _serde_float(value: float) -> str:
    """Format a binary64 exactly like serde_json (shortest round-trip digits).

    Uses ``repr(abs(value))`` for the shortest significant digits, derives the
    decimal (scientific) exponent, and emits fixed notation when that exponent
    is within ``[-5, 15]`` inclusive and scientific notation otherwise, with an
    explicit ``+`` on positive exponents, no leading exponent zeros, and a
    preserved ``-0.0``.
    """

    if not math.isfinite(value):
        raise ValueError("serde_json cannot encode a non-finite float")
    if value == 0.0:
        return "-0.0" if math.copysign(1.0, value) < 0.0 else "0.0"
    sign = "-" if value < 0.0 else ""
    text = repr(abs(value))
    if "e" in text or "E" in text:
        mantissa, _, exponent_text = text.replace("E", "e").partition("e")
        exp10 = int(exponent_text)
    else:
        mantissa, exp10 = text, 0
    integer, _, fraction = mantissa.partition(".")
    combined = integer + fraction
    stripped = combined.lstrip("0")
    leading_zeros = len(combined) - len(stripped)
    digits = stripped.rstrip("0") or "0"
    exponent = exp10 - len(fraction) + len(combined) - 1 - leading_zeros
    if -5 <= exponent <= 15:
        width = len(digits)
        if exponent >= 0:
            if exponent + 1 >= width:
                body = digits + "0" * (exponent + 1 - width) + ".0"
            else:
                body = digits[: exponent + 1] + "." + digits[exponent + 1 :]
        else:
            body = "0." + "0" * (-exponent - 1) + digits
    else:
        mantissa = digits if len(digits) == 1 else digits[0] + "." + digits[1:]
        body = f"{mantissa}e{'+' if exponent > 0 else '-'}{abs(exponent)}"
    return sign + body


def _serde_encode(value: Any) -> bytes:
    """Serialize a pre-normalized value to serde_json's compact byte form."""

    if value is None:
        return b"null"
    if value is True:
        return b"true"
    if value is False:
        return b"false"
    if isinstance(value, int):
        return str(value).encode("utf-8")
    if isinstance(value, float):
        return _serde_float(value).encode("utf-8")
    if isinstance(value, str):
        return encode_basestring(value).encode("utf-8")
    if isinstance(value, list):
        return b"[" + b",".join(_serde_encode(item) for item in value) + b"]"
    if isinstance(value, dict):
        members = []
        for key, member in value.items():
            if not isinstance(key, str):
                raise TypeError("serde_json object keys must be strings")
            members.append(
                encode_basestring(key).encode("utf-8") + b":" + _serde_encode(member)
            )
        return b"{" + b",".join(members) + b"}"
    raise TypeError(f"serde_json cannot encode {type(value).__name__}")


def _serde_sha256(value: Any) -> str:
    return hashlib.sha256(_serde_encode(value)).hexdigest()


def _V(value: Any) -> Any:
    """Recursively sort every object key (a serde_json::Value / BTreeMap value)."""

    if isinstance(value, dict):
        return {key: _V(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_V(item) for item in value]
    # serde_json without arbitrary_precision stores integer tokens outside its
    # i64/u64 domains as finite f64 Numbers. Signed TCV1 parents reject those
    # raw integers before this normalizer runs; standalone typed contracts do not.
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and not (-(2**63) <= value <= 2**64 - 1)
    ):
        try:
            converted = float(value)
        except OverflowError as error:
            raise ContractError(
                "integer is outside serde_json's finite number range"
            ) from error
        require(
            math.isfinite(converted),
            "integer is outside serde_json's finite number range",
        )
        return converted
    return value


def _BM(mapping: Any, value_normalizer=lambda item: item) -> dict:
    """Normalize a BTreeMap: keys sorted lexicographically, values transformed."""

    require(isinstance(mapping, dict), "typed serde map must be an object")
    return {key: value_normalizer(mapping[key]) for key in sorted(mapping)}


def _L(values: Any, value_normalizer=lambda item: item) -> list:
    """Normalize a Rust Vec without accepting a wrong JSON container type."""

    require(isinstance(values, list), "typed serde Vec must be an array")
    return [value_normalizer(value) for value in values]


def _T2(values: Any, value_normalizer=lambda item: item) -> list:
    """Normalize a Rust two-tuple encoded as a two-element JSON array."""

    require(
        isinstance(values, list) and len(values) == 2,
        "typed serde pair must be a two-element array",
    )
    return [value_normalizer(value) for value in values]


def _S(source: Any, fields: list) -> dict:
    """Reconstruct a typed struct in declared field order.

    Each field spec is ``{"name", "default"?, "transform"?, "skip"?}``: an
    absent source field falls back to its Rust serde default, an optional
    ``transform`` normalizes the value, and a ``skip`` predicate reproduces
    ``skip_serializing_if`` (drop None / false / empty / default).
    """

    require(isinstance(source, dict), "typed serde struct must be an object")
    result: dict[str, Any] = {}
    for field in fields:
        name = field["name"]
        raw = source.get(name, _MISSING)
        if raw is _MISSING:
            raw = field["default"]() if "default" in field else None
        value = field["transform"](raw) if "transform" in field else raw
        skip = field.get("skip")
        if skip is not None and skip(value):
            continue
        result[name] = value
    return result


def _skip_none(value: Any) -> bool:
    return value is None


def _skip_false(value: Any) -> bool:
    return value is False


def _skip_empty(value: Any) -> bool:
    return not value


def _sorted_set(values: Any) -> list:
    require(isinstance(values, list), "typed serde set must be an array")
    return sorted(set(values))


def _sorted_enum_set(values: Any, order: dict[str, int]) -> list:
    """Normalize a Rust ``BTreeSet<Enum>`` in the enum's derived Ord order."""

    require(isinstance(values, list), "typed serde enum set must be an array")
    return sorted(set(values), key=order.__getitem__)


def _norm_port(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "name"},
            {"name": "kind"},
            {"name": "representation", "default": lambda: None},
            {"name": "cardinality"},
            {"name": "unit_level", "skip": _skip_none},
            {"name": "alignment_key", "skip": _skip_none},
            {"name": "target_level", "skip": _skip_none},
            {"name": "description", "default": lambda: ""},
        ],
    )


def _norm_ports(source: Any) -> list:
    return _L(source, _norm_port)


def _norm_port_schema(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "inputs", "default": lambda: [], "transform": _norm_ports},
            {"name": "outputs", "default": lambda: [], "transform": _norm_ports},
        ],
    )


def _norm_relation_contract(source: Any) -> Any:
    if source is None:
        return None
    return _S(
        source,
        [
            {"name": "relation_fingerprint", "skip": _skip_none},
            {"name": "required", "default": lambda: False, "skip": _skip_false},
        ],
    )


def _norm_edge_contract(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "kind"},
            {"name": "representation", "default": lambda: None},
            {"name": "unit_level", "skip": _skip_none},
            {"name": "alignment_key", "skip": _skip_none},
            {"name": "target_level", "skip": _skip_none},
            {
                "name": "relation_contract",
                "transform": _norm_relation_contract,
                "skip": _skip_none,
            },
            {"name": "allows_broadcast", "default": lambda: False, "skip": _skip_false},
            {"name": "missingness_policy", "skip": _skip_none},
            {"name": "requires_oof", "default": lambda: False},
            {"name": "requires_fold_alignment", "default": lambda: False},
            {"name": "propagates_lineage", "default": lambda: True},
        ],
    )


def _norm_port_ref(source: Any) -> dict:
    return _S(source, [{"name": "node_id"}, {"name": "port_name"}])


def _norm_edge(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "source", "transform": _norm_port_ref},
            {"name": "target", "transform": _norm_port_ref},
            {"name": "contract", "transform": _norm_edge_contract},
        ],
    )


def _norm_node(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "id"},
            {"name": "kind"},
            {"name": "operator", "default": lambda: None, "transform": _V},
            {
                "name": "params",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
            },
            {"name": "ports", "default": lambda: {}, "transform": _norm_port_schema},
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
            },
            {"name": "seed_label", "default": lambda: None},
        ],
    )


def _normalize_graph_spec(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "id"},
            {
                "name": "interface",
                "default": lambda: {},
                "transform": _norm_port_schema,
            },
            {
                "name": "nodes",
                "default": lambda: [],
                "transform": lambda nodes: _L(nodes, _norm_node),
            },
            {
                "name": "edges",
                "default": lambda: [],
                "transform": lambda edges: _L(edges, _norm_edge),
            },
            {"name": "search_space_fingerprint", "default": lambda: None},
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
            },
        ],
    )


def _norm_leakage_policy(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "split_unit", "default": lambda: "physical_sample"},
            {"name": "forbid_origin_cross_fold", "default": lambda: True},
            {
                "name": "allow_observation_split_with_shared_target",
                "default": lambda: False,
            },
            {"name": "require_group_ids", "default": lambda: False},
            {"name": "unsafe_flags", "default": lambda: [], "transform": _sorted_set},
        ],
    )


def _norm_aggregation_controller(source: Any) -> Any:
    if source is None:
        return None
    return _S(
        source,
        [
            {"name": "controller_id"},
            {"name": "params", "default": lambda: {}, "transform": _V},
        ],
    )


def _norm_aggregation_policy(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "aggregation_level", "default": lambda: "sample"},
            {"name": "method", "default": lambda: "mean"},
            {"name": "weights", "default": lambda: "none"},
            {
                "name": "custom_controller",
                "transform": _norm_aggregation_controller,
                "skip": _skip_none,
            },
            {"name": "emit_parallel_metrics", "default": lambda: True},
            {"name": "selection_metric_level", "default": lambda: "sample"},
            {"name": "store_raw_predictions", "default": lambda: True},
            {"name": "store_aggregated_predictions", "default": lambda: True},
        ],
    )


def _norm_fold_assignment(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "fold_id"},
            {"name": "train_sample_ids", "transform": _L},
            {"name": "validation_sample_ids", "transform": _L},
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
            },
        ],
    )


def _norm_fold_set(source: Any) -> Any:
    if source is None:
        return None
    return _S(
        source,
        [
            {"name": "id"},
            {"name": "sample_ids", "transform": _L},
            {
                "name": "folds",
                "default": lambda: [],
                "transform": lambda folds: _L(folds, _norm_fold_assignment),
            },
            {
                "name": "sample_groups",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
            },
            {
                "name": "partition_mode",
                "default": lambda: "partition",
                "skip": lambda value: value == "partition",
            },
            {
                "name": "train_exclusion",
                "default": lambda: "relations",
                "skip": lambda value: value == "relations",
            },
            {
                "name": "target_missing_sample_ids",
                "default": lambda: [],
                "transform": _L,
                "skip": lambda value: value == [],
            },
        ],
    )


def _norm_nested_cv(source: Any) -> Any:
    if source is None:
        return None
    require(isinstance(source, dict), "typed serde struct must be an object")
    if source.get("kind") == "group_kfold":
        return _S(source, [{"name": "kind"}, {"name": "n_splits"}])
    return _S(
        source,
        [
            {"name": "kind"},
            {"name": "n_splits"},
            {"name": "shuffle", "default": lambda: False},
            {"name": "seed"},
        ],
    )


def _norm_split_invocation(source: Any) -> Any:
    if source is None:
        return None
    return _S(
        source,
        [
            {"name": "id"},
            {"name": "controller_id", "default": lambda: None},
            {
                "name": "leakage_policy",
                "default": lambda: {},
                "transform": _norm_leakage_policy,
            },
            {
                "name": "params",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
            },
            {"name": "fold_set", "default": lambda: None, "transform": _norm_fold_set},
        ],
    )


def _norm_choice_ref(source: Any) -> dict:
    return _S(source, [{"name": "dimension"}, {"name": "label"}])


def _norm_param_override(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "node_id"},
            {
                "name": "params",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
            },
        ],
    )


def _norm_generation_choice(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "label"},
            {"name": "value", "transform": _V},
            {
                "name": "param_overrides",
                "default": lambda: [],
                "transform": lambda items: _L(items, _norm_param_override),
                "skip": _skip_empty,
            },
            {"name": "active_subsequence", "skip": _skip_none},
        ],
    )


def _norm_generation_dimension(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "name"},
            {
                "name": "choices",
                "default": lambda: [],
                "transform": lambda items: _L(items, _norm_generation_choice),
            },
        ],
    )


def _norm_generation_constraints(source: Any) -> dict:
    return _S(
        source,
        [
            {
                "name": "mutex",
                "default": lambda: [],
                "transform": lambda groups: _L(
                    groups, lambda group: _L(group, _norm_choice_ref)
                ),
                "skip": _skip_empty,
            },
            {
                "name": "requires",
                "default": lambda: [],
                "transform": lambda pairs: _L(
                    pairs, lambda pair: _T2(pair, _norm_choice_ref)
                ),
                "skip": _skip_empty,
            },
            {
                "name": "exclude",
                "default": lambda: [],
                "transform": lambda pairs: _L(
                    pairs, lambda pair: _T2(pair, _norm_choice_ref)
                ),
                "skip": _skip_empty,
            },
        ],
    )


def _norm_generation_spec(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "strategy", "default": lambda: "none"},
            {
                "name": "dimensions",
                "default": lambda: [],
                "transform": lambda items: _L(items, _norm_generation_dimension),
            },
            {"name": "max_variants", "default": lambda: None},
            {
                "name": "constraints",
                "default": lambda: {},
                "transform": _norm_generation_constraints,
                "skip": _skip_empty,
            },
        ],
    )


def _norm_augmentation_policy(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "sample_scope", "default": lambda: "train_only"},
            {"name": "feature_scope", "default": lambda: "train_only"},
            {"name": "require_origin_id", "default": lambda: True},
            {"name": "inherit_group", "default": lambda: True},
            {"name": "inherit_target", "default": lambda: True},
            {
                "name": "unsafe_flags",
                "default": lambda: [],
                "transform": _sorted_set,
                "skip": _skip_empty,
            },
        ],
    )


def _norm_feature_selection_policy(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "scope", "default": lambda: "none"},
            {"name": "store_masks", "default": lambda: True},
            {"name": "allow_schema_mismatch_on_join", "default": lambda: False},
        ],
    )


def _norm_shape_plan(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "node_id"},
            {"name": "input_granularity", "default": lambda: "sample"},
            {"name": "target_granularity", "default": lambda: "sample"},
            {"name": "fit_rows", "default": lambda: "fold_train"},
            {"name": "predict_rows", "default": lambda: "fold_validation"},
            {"name": "feature_namespace", "default": lambda: None},
            {"name": "feature_schema_fingerprint", "default": lambda: None},
            {"name": "target_space", "default": lambda: "raw"},
            {
                "name": "aggregation_policy",
                "default": lambda: {},
                "transform": _norm_aggregation_policy,
            },
            {
                "name": "augmentation_policy",
                "default": lambda: {},
                "transform": _norm_augmentation_policy,
            },
            {
                "name": "selection_policy",
                "default": lambda: {},
                "transform": _norm_feature_selection_policy,
            },
        ],
    )


def _norm_view_policy(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "fit_partition", "default": lambda: "fold_train"},
            {"name": "predict_partition", "default": lambda: "fold_validation"},
            {"name": "include_augmented_train", "default": lambda: False},
            {"name": "include_augmented_validation", "default": lambda: False},
            {"name": "include_excluded", "default": lambda: False},
            {"name": "require_sample_ids", "default": lambda: True},
            {
                "name": "unsafe_flags",
                "default": lambda: [],
                "transform": _sorted_set,
                "skip": _skip_empty,
            },
        ],
    )


def _norm_data_binding(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "node_id"},
            {"name": "input_name"},
            {"name": "request_id"},
            {"name": "schema_fingerprint"},
            {"name": "plan_fingerprint"},
            {"name": "relation_fingerprint", "default": lambda: None},
            {"name": "output_representation"},
            {"name": "feature_set_id", "default": lambda: None},
            {"name": "source_ids", "default": lambda: [], "transform": _L},
            {"name": "require_relations", "default": lambda: False},
            {
                "name": "view_policy",
                # DataBinding #[serde(default)] invokes DataViewPolicy::default
                # when the whole block is absent; that custom default enables
                # augmented training. Inside an explicitly present `{}`, the
                # field-level bool default is false.
                "default": lambda: {
                    "fit_partition": "fold_train",
                    "predict_partition": "fold_validation",
                    "include_augmented_train": True,
                    "include_augmented_validation": False,
                    "include_excluded": False,
                    "require_sample_ids": True,
                },
                "transform": _norm_view_policy,
            },
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
            },
        ],
    )


def _norm_data_view_selector(source: Any) -> dict:
    return _S(
        source,
        [
            {
                "name": "source_ids",
                "default": lambda: [],
                "transform": _L,
                "skip": _skip_empty,
            },
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
                "skip": _skip_empty,
            },
            {
                "name": "tags",
                "default": lambda: [],
                "transform": _L,
                "skip": _skip_empty,
            },
            {"name": "filter", "transform": _V, "skip": _skip_none},
        ],
    )


def _norm_branch_view_plan(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "view_id"},
            {"name": "branch_id"},
            {"name": "mode"},
            {
                "name": "selector",
                "default": lambda: {},
                "transform": _norm_data_view_selector,
            },
            {"name": "allow_overlap", "default": lambda: False},
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
                "skip": _skip_empty,
            },
        ],
    )


def _normalize_campaign_spec(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "id"},
            {"name": "root_seed"},
            {
                "name": "leakage_policy",
                "default": lambda: {},
                "transform": _norm_leakage_policy,
            },
            {
                "name": "aggregation_policy",
                "default": lambda: {},
                "transform": _norm_aggregation_policy,
            },
            {
                "name": "split_invocation",
                "default": lambda: None,
                "transform": _norm_split_invocation,
            },
            {
                "name": "generation",
                # CampaignSpec #[serde(default)] calls GenerationSpec::default,
                # whose max_variants is Some(1). An explicitly present `{}`
                # instead uses Option::default (None), so preserve the distinction.
                "default": lambda: {
                    "strategy": "none",
                    "dimensions": [],
                    "max_variants": 1,
                },
                "transform": _norm_generation_spec,
            },
            {
                "name": "shape_plans",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _norm_shape_plan),
            },
            {
                "name": "data_bindings",
                "default": lambda: {},
                "transform": lambda m: _BM(
                    m, lambda bindings: _L(bindings, _norm_data_binding)
                ),
            },
            {
                "name": "branch_view_plans",
                "default": lambda: [],
                "transform": lambda items: _L(items, _norm_branch_view_plan),
                "skip": _skip_empty,
            },
            {"name": "inner_cv", "transform": _norm_nested_cv, "skip": _skip_none},
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda m: _BM(m, _V),
            },
        ],
    )


def _norm_operator_selector(source: Any) -> dict:
    return _S(
        source,
        [
            {
                "name": "aliases",
                "default": lambda: [],
                "transform": _sorted_set,
                "skip": _skip_empty,
            },
            {
                "name": "classes",
                "default": lambda: [],
                "transform": _sorted_set,
                "skip": _skip_empty,
            },
            {
                "name": "class_prefixes",
                "default": lambda: [],
                "transform": _sorted_set,
                "skip": _skip_empty,
            },
            {
                "name": "functions",
                "default": lambda: [],
                "transform": _sorted_set,
                "skip": _skip_empty,
            },
            {
                "name": "refs",
                "default": lambda: [],
                "transform": _sorted_set,
                "skip": _skip_empty,
            },
            {
                "name": "types",
                "default": lambda: [],
                "transform": _sorted_set,
                "skip": _skip_empty,
            },
        ],
    )


def _norm_controller_manifest(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "controller_id"},
            {"name": "controller_version"},
            {"name": "operator_kind"},
            {"name": "priority", "default": lambda: 0},
            {
                "name": "supported_phases",
                "default": lambda: [],
                "transform": lambda values: _sorted_enum_set(values, W10_PHASE_ORDER),
            },
            {"name": "input_ports", "default": lambda: [], "transform": _norm_ports},
            {"name": "output_ports", "default": lambda: [], "transform": _norm_ports},
            {"name": "data_requirements", "default": lambda: None, "transform": _V},
            {
                "name": "capabilities",
                "default": lambda: [],
                "transform": lambda values: _sorted_enum_set(
                    values, W10_CAPABILITY_ORDER
                ),
            },
            {
                "name": "operator_selectors",
                "default": lambda: [],
                "transform": lambda items: _L(items, _norm_operator_selector),
                "skip": _skip_empty,
            },
            {"name": "fit_scope"},
            {"name": "rng_policy"},
            {"name": "artifact_policy"},
        ],
    )


def _normalize_controller_manifests(source: Any) -> dict:
    return _BM(source, _norm_controller_manifest)


def _norm_graph_plan(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "graph", "transform": _normalize_graph_spec},
            {"name": "topological_order", "transform": _L},
            {
                "name": "parallel_levels",
                "default": lambda: [],
                "transform": lambda levels: _L(levels, _L),
                "skip": _skip_empty,
            },
        ],
    )


def _norm_optional_shape_plan(source: Any) -> Any:
    return None if source is None else _norm_shape_plan(source)


def _norm_node_plan(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "node_id"},
            {"name": "kind"},
            {"name": "controller_id"},
            {"name": "controller_version"},
            {
                "name": "supported_phases",
                "transform": lambda values: _sorted_enum_set(values, W10_PHASE_ORDER),
            },
            {
                "name": "controller_capabilities",
                "default": lambda: [],
                "transform": lambda values: _sorted_enum_set(
                    values, W10_CAPABILITY_ORDER
                ),
            },
            {"name": "fit_scope"},
            {"name": "rng_policy"},
            {"name": "artifact_policy"},
            {"name": "input_nodes", "transform": _L},
            {"name": "output_nodes", "transform": _L},
            {"name": "shape_plan", "transform": _norm_optional_shape_plan},
            {
                "name": "data_bindings",
                "default": lambda: [],
                "transform": lambda bindings: _L(bindings, _norm_data_binding),
            },
            {
                "name": "params",
                "default": lambda: {},
                "transform": lambda params: _BM(params, _V),
                "skip": _skip_empty,
            },
            {
                "name": "inner_cv",
                "default": lambda: None,
                "transform": _norm_nested_cv,
                "skip": _skip_none,
            },
            {"name": "params_fingerprint"},
        ],
    )


def _norm_variant_plan(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "variant_id"},
            {
                "name": "choices",
                "default": lambda: {},
                "transform": lambda choices: _BM(choices, _norm_generation_choice),
            },
            {"name": "fingerprint"},
            {"name": "seed"},
        ],
    )


def _normalize_execution_plan(source: Any) -> dict:
    """Rebuild the complete typed ``ExecutionPlan`` serde representation."""

    return _S(
        source,
        [
            {"name": "id"},
            {"name": "graph_plan", "transform": _norm_graph_plan},
            {"name": "campaign", "transform": _normalize_campaign_spec},
            {
                "name": "node_plans",
                "transform": lambda plans: _BM(plans, _norm_node_plan),
            },
            {
                "name": "controller_manifests",
                "transform": _normalize_controller_manifests,
            },
            {
                "name": "variants",
                "transform": lambda variants: _L(variants, _norm_variant_plan),
            },
            {"name": "fold_set", "transform": _norm_fold_set},
            {"name": "graph_fingerprint"},
            {"name": "campaign_fingerprint"},
            {"name": "controller_fingerprint"},
        ],
    )


def _F(value: Any) -> Any:
    """Deserialize one JSON number through a Rust ``f64`` field."""

    if isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _norm_f64_matrix(values: Any) -> list:
    return _L(values, lambda row: _L(row, _F))


def _norm_training_data_identity(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "requirement_key"},
            {"name": "schema_fingerprint"},
            {"name": "plan_fingerprint"},
            {"name": "relation_fingerprint"},
            {"name": "data_content_fingerprint"},
            {"name": "target_content_fingerprint"},
            {"name": "identity_fingerprint"},
        ],
    )


def _norm_parameter_patch(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "schema_version"},
            {"name": "node_id"},
            {"name": "namespace"},
            {"name": "path", "transform": _L},
            {"name": "value", "transform": _V},
        ],
    )


def _norm_node_patch_policy(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "node_id"},
            {
                "name": "allowed_namespaces",
                "transform": lambda values: _sorted_enum_set(
                    values, W10_NAMESPACE_ORDER
                ),
            },
        ],
    )


def _norm_influence_requirement(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "node_id"},
            {"name": "kind"},
            {"name": "scope_id"},
            {"name": "phase"},
            {"name": "fold_id"},
            {"name": "physical_sample_ids", "transform": _L},
        ],
    )


def _norm_selection_metric(source: Any) -> dict:
    return _S(source, [{"name": "name"}, {"name": "objective"}])


def _norm_refit_slot_plan(source: Any) -> Any:
    if source is None:
        return None
    return _S(
        source,
        [
            {"name": "strategy"},
            {"name": "selection_level"},
            {"name": "member_count"},
            {"name": "selection_metric", "transform": _norm_selection_metric},
            {"name": "reduction_id", "skip": _skip_none},
        ],
    )


def _norm_stacking_fit_contract(source: Any) -> Any:
    if source is None:
        return None
    return _S(
        source,
        [
            {"name": "meta_training_features"},
            {"name": "inference_features"},
            {"name": "selection_protocol"},
            {"name": "meta_row_domain"},
            {"name": "final_reduction_id", "skip": _skip_none},
            {"name": "unsafe_allow_reuse_oof", "default": lambda: False},
        ],
    )


def _norm_selection_policy(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "id"},
            {"name": "metric", "transform": _norm_selection_metric},
            {"name": "required_metric_level", "skip": _skip_none},
            {"name": "require_finite", "default": lambda: True},
            {"name": "evaluation_scope", "skip": _skip_none},
            {
                "name": "refit_slot_plan",
                "transform": _norm_refit_slot_plan,
                "skip": _skip_none,
            },
            {
                "name": "stacking_fit_contract",
                "transform": _norm_stacking_fit_contract,
                "skip": _skip_none,
            },
            {"name": "reduction_id", "skip": _skip_none},
        ],
    )


def _norm_training_output_request(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "output_id"},
            {"name": "node_id"},
            {"name": "port_name", "skip": _skip_none},
            {"name": "prediction_level"},
            {"name": "unit_level"},
            {"name": "prediction_kind"},
            {"name": "target_names", "transform": _L},
            {"name": "target_units", "transform": _L},
            {
                "name": "class_labels",
                "transform": lambda values: _L(values, _L),
            },
            {"name": "output_order"},
            {"name": "target_space"},
        ],
    )


def _norm_training_scheduler(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "kind"},
            {"name": "backend", "default": lambda: None},
            {"name": "workers"},
        ],
    )


def _norm_training_resources(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "cpu_threads"},
            {"name": "memory_bytes", "skip": _skip_none},
            {"name": "gpu_devices", "transform": _L},
            {"name": "wall_time_ms", "skip": _skip_none},
        ],
    )


def _norm_training_artifacts(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "cv_artifacts"},
            {"name": "prediction_caches"},
            {"name": "fitted_artifacts"},
        ],
    )


def _norm_training_options(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "refit"},
            {"name": "refit_strategy"},
            {"name": "seed"},
            {"name": "selection", "transform": _norm_selection_policy},
            {"name": "selection_output_id"},
            {
                "name": "outputs",
                "transform": lambda values: _L(values, _norm_training_output_request),
            },
            {"name": "scheduler", "transform": _norm_training_scheduler},
            {"name": "resources", "transform": _norm_training_resources},
            {"name": "artifacts", "transform": _norm_training_artifacts},
        ],
    )


def _normalize_training_request(source: Any) -> dict:
    """Rebuild the complete typed ``TrainingRequest`` serde representation."""

    return _S(
        source,
        [
            {"name": "schema_version"},
            {"name": "request_id"},
            {"name": "plan_id"},
            {"name": "graph", "transform": _normalize_graph_spec},
            {"name": "campaign", "transform": _normalize_campaign_spec},
            {
                "name": "controller_manifests",
                "transform": lambda values: _L(values, _norm_controller_manifest),
            },
            {
                "name": "data_identities",
                "transform": lambda values: _L(values, _norm_training_data_identity),
            },
            {
                "name": "parameter_patches",
                "transform": lambda values: _L(values, _norm_parameter_patch),
            },
            {
                "name": "patch_policies",
                "transform": lambda values: _L(values, _norm_node_patch_policy),
            },
            {
                "name": "influence_requirements",
                "transform": lambda values: _L(values, _norm_influence_requirement),
            },
            {"name": "options", "transform": _norm_training_options},
            {"name": "request_fingerprint"},
        ],
    )


def _norm_output_binding(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "schema_version"},
            {"name": "binding_id"},
            {"name": "node_id"},
            {"name": "port_name"},
            {"name": "prediction_level"},
            {"name": "unit_level", "default": lambda: None},
            {"name": "prediction_kind"},
            {"name": "prediction_source"},
            {"name": "refit_strategy", "default": lambda: None},
            {"name": "aggregation_fingerprint"},
            {"name": "target_names", "transform": _L},
            {"name": "target_units", "transform": _L},
            {
                "name": "class_labels",
                "transform": lambda values: _L(values, _L),
            },
            {"name": "output_order"},
            {"name": "target_space"},
            {"name": "binding_fingerprint"},
        ],
    )


def _norm_prediction_unit(source: Any) -> dict:
    return _S(source, [{"name": "level"}, {"name": "id"}])


def _norm_prediction_block(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "prediction_id", "default": lambda: None},
            {"name": "producer_node"},
            {"name": "producer_port"},
            {"name": "partition"},
            {"name": "fold_id"},
            {"name": "sample_ids", "transform": _L},
            {"name": "values", "transform": _norm_f64_matrix},
            {"name": "target_names", "default": lambda: [], "transform": _L},
        ],
    )


def _norm_observation_prediction_block(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "prediction_id", "default": lambda: None},
            {"name": "producer_node"},
            {"name": "producer_port"},
            {"name": "partition"},
            {"name": "fold_id"},
            {"name": "observation_ids", "transform": _L},
            {"name": "values", "transform": _norm_f64_matrix},
            {
                "name": "weights",
                "default": lambda: [],
                "transform": lambda values: _L(values, _F),
                "skip": _skip_empty,
            },
            {"name": "target_names", "default": lambda: [], "transform": _L},
        ],
    )


def _norm_aggregated_prediction_block(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "prediction_id", "default": lambda: None},
            {"name": "producer_node"},
            {"name": "producer_port"},
            {"name": "partition"},
            {"name": "fold_id"},
            {"name": "level"},
            {
                "name": "unit_ids",
                "transform": lambda values: _L(values, _norm_prediction_unit),
            },
            {"name": "values", "transform": _norm_f64_matrix},
            {"name": "target_names", "default": lambda: [], "transform": _L},
        ],
    )


def _norm_bound_training_output(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "schema_version"},
            {"name": "binding", "transform": _norm_output_binding},
            {
                "name": "predictions",
                "transform": lambda values: _L(values, _norm_prediction_block),
            },
            {
                "name": "observation_predictions",
                "transform": lambda values: _L(
                    values, _norm_observation_prediction_block
                ),
            },
            {
                "name": "aggregated_predictions",
                "transform": lambda values: _L(
                    values, _norm_aggregated_prediction_block
                ),
            },
        ],
    )


def _norm_ranked_candidate(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "candidate_id"},
            {"name": "score", "transform": _F},
            {"name": "rank"},
        ],
    )


def _norm_selection_decision(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "policy_id"},
            {"name": "selected_candidate_id"},
            {"name": "metric_name"},
            {"name": "objective"},
            {"name": "metric_level", "skip": _skip_none},
            {"name": "evaluation_scope", "skip": _skip_none},
            {
                "name": "refit_slot_plan",
                "transform": _norm_refit_slot_plan,
                "skip": _skip_none,
            },
            {"name": "reduction_id", "skip": _skip_none},
            {"name": "selected_score", "transform": _F},
            {
                "name": "ranked_candidates",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_ranked_candidate),
            },
        ],
    )


def _norm_target_domain(source: Any) -> dict | None:
    if source is None:
        return None
    return _S(source, [
        {"name": "schema_version"}, {"name": "recipe_fingerprint"},
        {"name": "state_json"}, {"name": "state_fingerprint"},
        {"name": "fit_sample_ids", "transform": _L},
        {"name": "class_labels", "transform": lambda values: _L(values, _F)},
    ])


def _norm_regression_metric_report(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "target_domain", "skip": _skip_none, "transform": _norm_target_domain},
            {"name": "prediction_id", "default": lambda: None},
            {"name": "producer_node"},
            {"name": "producer_port"},
            {"name": "variant_id", "skip": _skip_none},
            {"name": "variant_label", "skip": _skip_none},
            {"name": "partition"},
            {"name": "fold_id"},
            {"name": "level"},
            {"name": "row_count"},
            {"name": "target_width"},
            {"name": "target_names", "default": lambda: [], "transform": _L},
            {"name": "metrics", "transform": lambda values: _BM(values, _F)},
            {"name": "metric_profile", "skip": _skip_none},
            {"name": "undefined_metrics", "default": lambda: {}, "skip": lambda value: value == {},
             "transform": lambda values: _BM(values)},
        ],
    )


def _norm_failed_variant(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "variant_id"},
            {
                "name": "choices",
                "transform": lambda choices: _BM(choices, _norm_generation_choice),
            },
            {"name": "error"},
        ],
    )


def _norm_score_set(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "schema_version"},
            {"name": "plan_id"},
            {"name": "selection_metric", "skip": _skip_none},
            {
                "name": "reports",
                "transform": lambda values: _L(values, _norm_regression_metric_report),
            },
            {
                "name": "failed_variants",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_failed_variant),
                "skip": _skip_empty,
            },
        ],
    )


def _norm_artifact_ref(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "id"},
            {"name": "kind"},
            {"name": "controller_id"},
            {"name": "backend", "skip": _skip_none},
            {"name": "uri", "skip": _skip_none},
            {"name": "content_fingerprint", "skip": _skip_none},
            {"name": "size_bytes"},
            {"name": "plugin", "skip": _skip_none},
            {"name": "plugin_version", "skip": _skip_none},
        ],
    )


def _norm_lineage_record(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "target_domain", "skip": _skip_none, "transform": _norm_target_domain},
            {"name": "record_id"},
            {"name": "run_id"},
            {"name": "node_id"},
            {"name": "phase"},
            {"name": "controller_id"},
            {"name": "controller_version"},
            {"name": "variant_id"},
            {"name": "fold_id"},
            {"name": "branch_path", "default": lambda: [], "transform": _L},
            {"name": "input_lineage", "default": lambda: [], "transform": _L},
            {
                "name": "artifact_refs",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_artifact_ref),
            },
            {"name": "params_fingerprint"},
            {"name": "data_model_shape_fingerprint"},
            {"name": "aggregation_policy_fingerprint"},
            {"name": "seed"},
            {"name": "unsafe_flags", "default": lambda: [], "transform": _sorted_set},
            {
                "name": "metrics",
                "default": lambda: {},
                "transform": lambda values: _BM(values, _F),
            },
        ],
    )


def _norm_bundle_prediction_requirement(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "producer_node"},
            {"name": "source_port"},
            {"name": "consumer_node"},
            {"name": "target_port"},
            {"name": "partition"},
            {"name": "prediction_level"},
            {"name": "fold_ids", "default": lambda: [], "transform": _L},
            {
                "name": "unit_ids",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_prediction_unit),
                "skip": _skip_empty,
            },
            {"name": "sample_ids", "default": lambda: [], "transform": _L},
            {"name": "prediction_width"},
            {"name": "target_names", "transform": _L},
        ],
    )


def _norm_cache_block_record(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "prediction_id", "default": lambda: None},
            {"name": "fold_id", "default": lambda: None},
            {"name": "prediction_level"},
            {"name": "row_count"},
            {
                "name": "unit_ids",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_prediction_unit),
                "skip": _skip_empty,
            },
            {"name": "sample_ids", "default": lambda: [], "transform": _L},
            {"name": "content_fingerprint"},
        ],
    )


def _norm_bundle_prediction_cache_record(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "requirement_key"},
            {"name": "cache_id"},
            {"name": "cache_namespace_fingerprints", "default": lambda: [], "skip": _skip_empty, "transform": _L},
            {"name": "format"},
            {"name": "partition"},
            {"name": "prediction_level"},
            {"name": "fold_ids", "default": lambda: [], "transform": _L},
            {
                "name": "unit_ids",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_prediction_unit),
                "skip": _skip_empty,
            },
            {"name": "sample_ids", "default": lambda: [], "transform": _L},
            {"name": "prediction_width"},
            {"name": "target_names", "transform": _L},
            {"name": "block_count"},
            {"name": "row_count"},
            {"name": "content_fingerprint"},
            {
                "name": "blocks",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_cache_block_record),
            },
        ],
    )


def _norm_prediction_cache_payload(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "requirement_key"},
            {"name": "cache_id"},
            {"name": "cache_namespace_fingerprints", "default": lambda: [], "skip": _skip_empty, "transform": _L},
            {"name": "format"},
            {"name": "partition"},
            {"name": "prediction_level"},
            {"name": "block_count"},
            {"name": "row_count"},
            {"name": "content_fingerprint"},
            {
                "name": "blocks",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_prediction_block),
            },
            {
                "name": "aggregated_blocks",
                "default": lambda: [],
                "transform": lambda values: _L(
                    values, _norm_aggregated_prediction_block
                ),
                "skip": _skip_empty,
            },
        ],
    )


def _norm_prediction_cache_payload_set(source: Any) -> Any:
    if source is None:
        return None
    return _S(
        source,
        [
            {"name": "bundle_id"},
            {"name": "schema_version"},
            {
                "name": "caches",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_prediction_cache_payload),
            },
        ],
    )


def _norm_combination_plan(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "mode", "default": lambda: "cartesian"},
            {
                "name": "component_source_ids",
                "default": lambda: [],
                "transform": _L,
                "skip": _skip_empty,
            },
            {
                "name": "component_unit_ids",
                "default": lambda: [],
                "transform": _L,
                "skip": _skip_empty,
            },
            {"name": "match_key", "skip": _skip_none},
            {"name": "reference_source_id", "skip": _skip_none},
            {"name": "seed", "skip": _skip_none},
            {"name": "cap", "skip": _skip_none},
            {"name": "budget", "skip": _skip_none},
            {"name": "missing_source_policy", "skip": _skip_none},
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda value: _BM(value, _V),
                "skip": _skip_empty,
            },
        ],
    )


def _norm_representation_plan(source: Any) -> dict:
    kind = source.get("kind") if isinstance(source, dict) else None
    fields: list[dict[str, Any]] = [{"name": "kind"}]
    if kind == "aggregate":
        fields += [
            {"name": "input_unit_level"},
            {"name": "output_unit_level"},
            {"name": "reducer_id", "skip": _skip_none},
            {"name": "method", "skip": _skip_none},
            {"name": "cardinality"},
        ]
    elif kind in {"cartesian_product", "monte_carlo_cartesian"}:
        fields += [
            {"name": "combination_plan", "transform": _norm_combination_plan},
            {"name": "output_unit_level"},
            {"name": "cardinality"},
            {"name": "preserve_provenance", "default": lambda: True},
        ]
    elif kind == "stack_fixed":
        fields += [
            {"name": "output_unit_level"},
            {"name": "cardinality"},
            {"name": "expected_cardinality"},
            {
                "name": "component_source_ids",
                "default": lambda: [],
                "transform": _L,
                "skip": _skip_empty,
            },
        ]
    else:
        fields += [
            {"name": "output_unit_level"},
            {"name": "cardinality"},
            {"name": "expected_cardinality"},
            {"name": "missing_source_policy"},
            {"name": "requires_missing_masks", "default": lambda: True},
            {
                "name": "component_source_ids",
                "default": lambda: [],
                "transform": _L,
                "skip": _skip_empty,
            },
        ]
    return _S(source, fields)


def _norm_representation_compatibility(source: Any) -> Any:
    if source is None:
        return None
    return _S(
        source,
        [
            {"name": "policy"},
            {"name": "outcome"},
            {"name": "fallback_used", "skip": _skip_none},
            {"name": "warning_severity", "skip": _skip_none},
            {"name": "affected_source_count", "default": lambda: 0},
            {"name": "affected_repetition_count", "default": lambda: 0},
            {"name": "affected_sample_count", "default": lambda: 0},
            {"name": "train_relation_fingerprint", "skip": _skip_none},
            {"name": "predict_relation_fingerprint", "skip": _skip_none},
            {"name": "train_unit_count", "skip": _skip_none},
            {"name": "predict_unit_count", "skip": _skip_none},
            {"name": "fixed_width_required", "default": lambda: False},
            {"name": "final_reducer_stabilizes_output", "default": lambda: False},
            {"name": "cartesian_combo_count_changed", "default": lambda: False},
            {"name": "late_fusion_branch_delta", "default": lambda: False},
            {
                "name": "messages",
                "default": lambda: [],
                "transform": _L,
                "skip": _skip_empty,
            },
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda value: _BM(value, _V),
                "skip": _skip_empty,
            },
        ],
    )


def _norm_sample_observation_mapping(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "physical_sample_id"},
            {"name": "source_id"},
            {"name": "observation_ids", "transform": _L},
        ],
    )


def _norm_combo_selection(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "combo_unit_id"},
            {"name": "physical_sample_id"},
            {"name": "component_observation_ids", "transform": _L},
            {"name": "seed", "skip": _skip_none},
        ],
    )


def _norm_representation_replay_manifest(source: Any) -> Any:
    if source is None:
        return None
    return _S(
        source,
        [
            {"name": "manifest_id"},
            {"name": "representation_plan", "transform": _norm_representation_plan},
            {
                "name": "combination_plan",
                "transform": lambda value: (
                    None if value is None else _norm_combination_plan(value)
                ),
                "skip": _skip_none,
            },
            {"name": "output_unit_level"},
            {"name": "output_representation", "skip": _skip_none},
            {"name": "relation_fingerprint", "skip": _skip_none},
            {"name": "feature_schema_fingerprint", "skip": _skip_none},
            {"name": "final_reduction_id", "skip": _skip_none},
            {
                "name": "sample_observation_mapping",
                "default": lambda: [],
                "transform": lambda values: _L(
                    values, _norm_sample_observation_mapping
                ),
                "skip": _skip_empty,
            },
            {
                "name": "combo_selection",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_combo_selection),
                "skip": _skip_empty,
            },
            {
                "name": "qc_policy_refs",
                "default": lambda: [],
                "transform": _L,
                "skip": _skip_empty,
            },
            {
                "name": "outlier_policy_refs",
                "default": lambda: [],
                "transform": _L,
                "skip": _skip_empty,
            },
            {"name": "missing_source_policy", "skip": _skip_none},
            {"name": "missing_repetition_policy", "skip": _skip_none},
            {"name": "prediction_representation", "skip": _skip_none},
            {"name": "final_output_unit_level", "skip": _skip_none},
            {
                "name": "train_compatibility",
                "transform": _norm_representation_compatibility,
                "skip": _skip_none,
            },
            {
                "name": "predict_compatibility",
                "transform": _norm_representation_compatibility,
                "skip": _skip_none,
            },
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda value: _BM(value, _V),
                "skip": _skip_empty,
            },
        ],
    )


def _norm_bundle_data_requirement(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "node_id"},
            {"name": "input_name"},
            {"name": "schema_fingerprint"},
            {"name": "plan_fingerprint"},
            {"name": "relation_fingerprint", "default": lambda: None},
            {"name": "output_representation"},
            {"name": "feature_set_id", "default": lambda: None},
            {
                "name": "representation_replay_manifest",
                "transform": _norm_representation_replay_manifest,
                "skip": _skip_none,
            },
            {
                "name": "representation_compatibility",
                "transform": _norm_representation_compatibility,
                "skip": _skip_none,
            },
        ],
    )


def _norm_refit_artifact_record(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "node_id"},
            {"name": "controller_id"},
            {"name": "artifact", "transform": _norm_artifact_ref},
            {"name": "params_fingerprint"},
            {
                "name": "data_requirement_keys",
                "default": lambda: [],
                "transform": _L,
            },
            {
                "name": "prediction_requirement_keys",
                "default": lambda: [],
                "transform": _L,
            },
        ],
    )


def _norm_execution_bundle(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "bundle_id"},
            {"name": "schema_version"},
            {"name": "plan_id"},
            {"name": "graph_fingerprint"},
            {"name": "campaign_fingerprint"},
            {"name": "controller_fingerprint"},
            {"name": "selected_variant_id", "default": lambda: None},
            {
                "name": "selections",
                "default": lambda: {},
                "transform": lambda value: _BM(value, _norm_selection_decision),
            },
            {
                "name": "refit_artifacts",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_refit_artifact_record),
            },
            {
                "name": "prediction_requirements",
                "default": lambda: [],
                "transform": lambda values: _L(
                    values, _norm_bundle_prediction_requirement
                ),
            },
            {
                "name": "prediction_caches",
                "default": lambda: [],
                "transform": lambda values: _L(
                    values, _norm_bundle_prediction_cache_record
                ),
            },
            {
                "name": "scores",
                "transform": lambda value: (
                    None if value is None else _norm_score_set(value)
                ),
                "skip": _skip_none,
            },
            {
                "name": "data_requirements",
                "default": lambda: [],
                "transform": lambda values: _L(values, _norm_bundle_data_requirement),
            },
            {"name": "unsafe_flags", "default": lambda: [], "transform": _sorted_set},
            {
                "name": "metadata",
                "default": lambda: {},
                "transform": lambda value: _BM(value, _V),
            },
        ],
    )


def _norm_influence_entry(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "kind"},
            {"name": "scope_id"},
            {"name": "node_id"},
            {"name": "physical_sample_ids", "transform": _L},
            {"name": "origin_sample_ids", "transform": _L},
            {"name": "group_ids", "transform": _L},
        ],
    )


def _norm_influence_manifest(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "schema_version"},
            {"name": "relation_fingerprint"},
            {
                "name": "entries",
                "transform": lambda values: _L(values, _norm_influence_entry),
            },
            {"name": "manifest_fingerprint"},
        ],
    )


def _norm_training_refit_outcome(source: Any) -> dict:
    return _S(
        source,
        [{"name": "requested"}, {"name": "status"}, {"name": "strategy"}],
    )


def _normalize_training_outcome(source: Any) -> dict:
    """Rebuild the complete typed ``TrainingOutcome`` serde representation."""

    return _S(
        source,
        [
            {"name": "schema_version"},
            {"name": "outcome_id"},
            {"name": "run_id"},
            {"name": "training_request_fingerprint"},
            {
                "name": "data_identities",
                "transform": lambda values: _L(values, _norm_training_data_identity),
            },
            {"name": "selection_output_id"},
            {"name": "effective_plan", "transform": _normalize_execution_plan},
            {"name": "effective_plan_fingerprint"},
            {"name": "selected_variant_id"},
            {"name": "selected_variant_fingerprint"},
            {
                "name": "parameter_patches",
                "transform": lambda values: _L(values, _norm_parameter_patch),
            },
            {"name": "refit", "transform": _norm_training_refit_outcome},
            {"name": "score_set", "transform": _norm_score_set},
            {
                "name": "outputs",
                "transform": lambda values: _L(values, _norm_bound_training_output),
            },
            {
                "name": "lineage",
                "transform": lambda values: _L(values, _norm_lineage_record),
            },
            {
                "name": "portable_prediction_caches",
                "transform": _norm_prediction_cache_payload_set,
            },
            {"name": "training_influence", "transform": _norm_influence_manifest},
            {"name": "execution_bundle", "transform": _norm_execution_bundle},
            {"name": "replayable_phases", "transform": _L},
            {"name": "warnings", "transform": _L},
            {
                "name": "diagnostics",
                "transform": lambda value: _BM(value, _V),
            },
            {"name": "outcome_fingerprint"},
        ],
    )


def _norm_predictor_template(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "graph", "transform": _normalize_graph_spec},
            {"name": "campaign", "transform": _normalize_campaign_spec},
            {
                "name": "controller_manifests",
                "transform": _normalize_controller_manifests,
            },
            {"name": "template_fingerprint"},
        ],
    )


def _norm_training_outcome_ref(source: Any) -> dict:
    return _S(
        source,
        [
            {"name": "outcome_id"},
            {"name": "outcome_fingerprint"},
            {"name": "training_request_fingerprint"},
            {"name": "effective_plan_fingerprint"},
            {"name": "execution_bundle_id"},
            {"name": "execution_bundle_fingerprint"},
            {"name": "output_binding_fingerprints", "transform": _L},
            {"name": "training_influence_fingerprint"},
            {"name": "data_identities_fingerprint"},
        ],
    )


def _norm_package_artifact_binding(source: Any) -> dict:
    return _S(source, [{"name": "artifact_id"}, {"name": "load_mode"}])


def _normalize_portable_predictor_package(source: Any) -> dict:
    """Rebuild the typed ``PortablePredictorPackage`` serde representation."""

    return _S(
        source,
        [
            {"name": "schema_version"},
            {"name": "package_id"},
            {"name": "template", "transform": _norm_predictor_template},
            {"name": "training_request_fingerprint"},
            {"name": "training_outcome", "transform": _norm_training_outcome_ref},
            {"name": "effective_plan", "transform": _normalize_execution_plan},
            {"name": "execution_bundle", "transform": _norm_execution_bundle},
            {
                "name": "output_bindings",
                "transform": lambda values: _L(values, _norm_output_binding),
            },
            {"name": "predictor_node_ids", "transform": _L},
            {"name": "training_influence", "transform": _norm_influence_manifest},
            {
                "name": "data_identities",
                "transform": lambda values: _L(values, _norm_training_data_identity),
            },
            {"name": "fitted_artifact_mode"},
            {
                "name": "artifact_bindings",
                "transform": lambda values: _L(values, _norm_package_artifact_binding),
            },
            {"name": "package_fingerprint"},
        ],
    )
