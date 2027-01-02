"""Shared strict JSON, Draft 2020-12, and canonical identity checks."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import unicodedata
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import (
    SchemaError,
    ValidationError,
)
from referencing import (
    Registry,
    Resource,
)
from referencing.exceptions import Unresolvable

from .paths import (
    CONFORMAL_INT_MAX,
    CONFORMAL_INT_MIN,
    CONFORMAL_TCV1_PREFIX,
    ENTITY_UNIT_LEVELS,
    DATA_NAME_RE,
    IDENTIFIER_RE,
    SHA256_RE,
)


class ContractError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def reject_nonstandard_json_constant(token: str) -> None:
    raise ContractError(f"non-standard JSON numeric constant `{token}` is forbidden")


def reject_duplicate_members(
    pairs: list[tuple[str, Any]], label: str | Path
) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in document, f"duplicate JSON member `{key}` in {label}")
        document[key] = value
    return document


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(
                handle,
                object_pairs_hook=lambda pairs: reject_duplicate_members(pairs, path),
                parse_constant=reject_nonstandard_json_constant,
            )
    except FileNotFoundError as exc:
        raise ContractError(f"missing JSON file: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"invalid JSON in {path}: {exc}") from exc


def build_local_schema_registry(root: Path) -> tuple[Registry, dict[str, dict[str, Any]]]:
    """Build an offline Draft 2020-12 registry from published local schemas."""

    registry = Registry()
    schemas: dict[str, dict[str, Any]] = {}
    for path in sorted((root / "docs/contracts").glob("*.schema.json")):
        schema = load_json(path)
        require(isinstance(schema, dict), f"JSON Schema {path} must be an object")
        schema_id = schema.get("$id")
        require_non_empty_string(schema_id, f"JSON Schema {path}.$id")
        require(
            schema_id not in schemas, f"duplicate local JSON Schema $id `{schema_id}`"
        )
        try:
            Draft202012Validator.check_schema(schema)
            resource = Resource.from_contents(schema)
        except SchemaError as exc:
            raise ContractError(
                f"invalid Draft 2020-12 schema {path}: {exc.message}"
            ) from exc
        schemas[schema_id] = schema
        registry = registry.with_resource(schema_id, resource)
    for schema_id, schema in schemas.items():
        references: list[str] = []

        def collect_references(value: Any) -> None:
            if isinstance(value, dict):
                reference = value.get("$ref")
                if isinstance(reference, str):
                    references.append(reference)
                for member in value.values():
                    collect_references(member)
            elif isinstance(value, list):
                for member in value:
                    collect_references(member)

        collect_references(schema)
        resolver = registry.resolver(schema_id)
        for reference in references:
            try:
                resolver.lookup(reference)
            except Unresolvable as exc:
                raise ContractError(
                    f"schema `{schema_id}` has unresolved local $ref `{reference}`: {exc}"
                ) from exc
    return registry, schemas


def json_schema_error_path(error: ValidationError) -> str:
    path = "$"
    for member in error.absolute_path:
        path += f"[{member}]" if isinstance(member, int) else f".{member}"
    return path


def validate_draft_2020_instance(
    instance: Any,
    schema: dict[str, Any],
    registry: Registry,
    label: str,
) -> None:
    """Validate one instance without permitting remote schema retrieval."""

    try:
        errors = sorted(
            Draft202012Validator(schema, registry=registry).iter_errors(instance),
            key=lambda error: tuple(str(member) for member in error.absolute_path),
        )
    except Unresolvable as exc:
        raise ContractError(
            f"{label} has an unresolved local JSON Schema reference: {exc}"
        ) from exc
    if errors:
        error = errors[0]
        raise ContractError(
            f"{label} fails Draft 2020-12 at {json_schema_error_path(error)}: {error.message}"
        )


def load_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ContractError(f"missing text file: {path}") from exc


def require_non_empty_string(value: Any, label: str) -> None:
    require(
        isinstance(value, str) and bool(value), f"{label} must be a non-empty string"
    )


def require_sha256(value: Any, label: str) -> None:
    require(
        isinstance(value, str) and SHA256_RE.fullmatch(value) is not None,
        f"{label} must be a 64-character hex digest",
    )


def require_identifier(value: Any, label: str) -> None:
    require(
        isinstance(value, str) and IDENTIFIER_RE.fullmatch(value) is not None,
        f"{label} must be a DAG-ML identifier",
    )


def require_data_name(value: Any, label: str) -> None:
    require(
        isinstance(value, str) and DATA_NAME_RE.fullmatch(value) is not None,
        f"{label} must be a name of 1 to 128 characters without control characters",
    )


def require_optional_non_empty_string(value: Any, label: str) -> None:
    if value is not None:
        require_non_empty_string(value, label)


def require_optional_identifier(value: Any, label: str) -> None:
    if value is not None:
        require_identifier(value, label)


def require_optional_unit_level(value: Any, label: str) -> None:
    if value is not None:
        require(value in ENTITY_UNIT_LEVELS, f"{label} has invalid entity unit level")


def require_no_unknown_keys(
    value: dict[str, Any], allowed: set[str], label: str
) -> None:
    extra = set(value) - allowed
    require(not extra, f"{label} contains unknown field(s): {sorted(extra)}")


def require_positive_int(value: Any, label: str) -> None:
    require(
        isinstance(value, int) and not isinstance(value, bool) and value > 0,
        f"{label} must be a positive integer",
    )


def require_non_negative_int(value: Any, label: str) -> None:
    require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{label} must be a non-negative integer",
    )


def validate_optional_string_array(value: Any, label: str) -> list[str]:
    if value is None:
        return []
    require(isinstance(value, list), f"{label} must be an array")
    for index, item in enumerate(value):
        require_non_empty_string(item, f"{label}[{index}]")
    require(len(set(value)) == len(value), f"{label} contains duplicates")
    return value


def validate_metadata_object(value: Any, label: str) -> None:
    if value is None:
        return
    require(isinstance(value, dict), f"{label} must be an object")
    for key in value:
        require_non_empty_string(key, f"{label} key")


def require_version_one(value: Any, label: str) -> None:
    require(
        isinstance(value, int) and not isinstance(value, bool) and value == 1,
        f"{label} schema_version must be integer 1",
    )


def strict_utf8_nfc(value: str, label: str) -> tuple[str, bytes]:
    require(isinstance(value, str), f"{label} must be a string")
    normalized = unicodedata.normalize("NFC", value)
    try:
        encoded = normalized.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ContractError(f"{label} contains a Unicode surrogate") from exc
    return normalized, encoded


def validate_strict_json_value(value: Any, label: str) -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        require(
            CONFORMAL_INT_MIN <= value <= CONFORMAL_INT_MAX,
            f"{label} integer is outside the TCV1 serde-compatible range",
        )
        return
    if isinstance(value, float):
        require(math.isfinite(value), f"{label} must not contain a non-finite float")
        return
    if isinstance(value, str):
        strict_utf8_nfc(value, label)
        return
    if isinstance(value, list):
        for index, member in enumerate(value):
            validate_strict_json_value(member, f"{label}[{index}]")
        return
    if isinstance(value, dict):
        normalized_keys: set[bytes] = set()
        for key, member in value.items():
            normalized, encoded = strict_utf8_nfc(key, f"{label} object key")
            require(
                encoded not in normalized_keys,
                f"{label} has colliding NFC object keys including `{normalized}`",
            )
            normalized_keys.add(encoded)
            validate_strict_json_value(member, f"{label}.{normalized}")
        return
    raise ContractError(
        f"{label} contains a non-JSON value of type {type(value).__name__}"
    )


def tcv1_u64(value: int) -> bytes:
    require(0 <= value <= 2**64 - 1, "TCV1 length/count exceeds u64")
    return struct.pack(">Q", value)


def dagml_tcv1_encode_value(value: Any, label: str = "TCV1 value") -> bytes:
    validate_strict_json_value(value, label)
    if value is None:
        return b"N"
    if value is False:
        return b"F"
    if value is True:
        return b"T"
    if isinstance(value, int):
        payload = str(value).encode("ascii")
        return b"I" + tcv1_u64(len(payload)) + payload
    if isinstance(value, float):
        normalized = 0.0 if value == 0.0 else value
        return b"D" + struct.pack(">d", normalized)
    if isinstance(value, str):
        _, payload = strict_utf8_nfc(value, label)
        return b"S" + tcv1_u64(len(payload)) + payload
    if isinstance(value, list):
        return (
            b"A"
            + tcv1_u64(len(value))
            + b"".join(
                dagml_tcv1_encode_value(member, f"{label}[{index}]")
                for index, member in enumerate(value)
            )
        )
    if isinstance(value, dict):
        normalized_items: list[tuple[bytes, str, Any]] = []
        seen: set[bytes] = set()
        for key, member in value.items():
            normalized, encoded = strict_utf8_nfc(key, f"{label} object key")
            require(encoded not in seen, f"{label} has colliding NFC object keys")
            seen.add(encoded)
            normalized_items.append((encoded, normalized, member))
        normalized_items.sort(key=lambda item: item[0])
        payload = bytearray(b"O" + tcv1_u64(len(normalized_items)))
        for _encoded, normalized, member in normalized_items:
            payload.extend(dagml_tcv1_encode_value(normalized, f"{label} key"))
            payload.extend(dagml_tcv1_encode_value(member, f"{label}.{normalized}"))
        return bytes(payload)
    raise AssertionError("strict JSON validation accepted an unsupported TCV1 value")


def dagml_tcv1_preimage(value: Any) -> bytes:
    return CONFORMAL_TCV1_PREFIX + dagml_tcv1_encode_value(value)


def dagml_tcv1_sha256(value: Any) -> str:
    return hashlib.sha256(dagml_tcv1_preimage(value)).hexdigest()


def require_exact_keys(
    value: Any,
    required: set[str],
    optional: set[str],
    label: str,
) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} must be an object")
    missing = required - set(value)
    require(not missing, f"{label} is missing required field(s): {sorted(missing)}")
    require_no_unknown_keys(value, required | optional, label)
    return value


def validate_sorted_identifiers(
    value: Any,
    label: str,
    *,
    require_non_empty: bool,
) -> list[str]:
    require(isinstance(value, list), f"{label} must be an array")
    if require_non_empty:
        require(bool(value), f"{label} must be a non-empty array")
    for index, item in enumerate(value):
        require_identifier(item, f"{label}[{index}]")
    require(value == sorted(value), f"{label} must be sorted")
    require(len(set(value)) == len(value), f"{label} must contain unique identifiers")
    return value


def validate_ordered_unique_identifiers(
    value: Any,
    label: str,
    *,
    require_non_empty: bool,
) -> list[str]:
    require(isinstance(value, list), f"{label} must be an array")
    if require_non_empty:
        require(bool(value), f"{label} must be a non-empty array")
    for index, item in enumerate(value):
        require_identifier(item, f"{label}[{index}]")
    require(len(set(value)) == len(value), f"{label} must contain unique identifiers")
    return value


def validate_ordered_unique_strings(
    value: Any,
    label: str,
    *,
    require_non_empty: bool,
) -> list[str]:
    require(isinstance(value, list), f"{label} must be an array")
    if require_non_empty:
        require(bool(value), f"{label} must be a non-empty array")
    for index, item in enumerate(value):
        require_non_empty_string(item, f"{label}[{index}]")
    require(len(set(value)) == len(value), f"{label} must contain unique values")
    return value


def apply_json_pointer_mutation(
    value: Any, path: Any, replacement: Any, label: str
) -> Any:
    require(isinstance(path, str) and path.startswith("/"), f"{label}.path is invalid")
    mutated = copy.deepcopy(value)
    tokens = [
        token.replace("~1", "/").replace("~0", "~") for token in path[1:].split("/")
    ]
    require(all(token for token in tokens), f"{label}.path contains an empty token")
    cursor = mutated
    for token in tokens[:-1]:
        if isinstance(cursor, list):
            try:
                index = int(token)
            except ValueError as exc:
                raise ContractError(
                    f"{label}.path list token `{token}` is not an index"
                ) from exc
            require(
                0 <= index < len(cursor), f"{label}.path index {index} is out of range"
            )
            cursor = cursor[index]
        else:
            require(
                isinstance(cursor, dict),
                f"{label}.path cannot descend through a scalar",
            )
            require(token in cursor, f"{label}.path references missing key `{token}`")
            cursor = cursor[token]
    final = tokens[-1]
    if isinstance(cursor, list):
        try:
            index = int(final)
        except ValueError as exc:
            raise ContractError(
                f"{label}.path final token `{final}` is not an index"
            ) from exc
        require(0 <= index < len(cursor), f"{label}.path index {index} is out of range")
        cursor[index] = replacement
    else:
        require(isinstance(cursor, dict), f"{label}.path cannot update a scalar")
        require(final in cursor, f"{label}.path references missing key `{final}`")
        cursor[final] = replacement
    return mutated


def expect_contract_error(action: Any, expected: Any, label: str) -> None:
    require_non_empty_string(expected, f"{label}.expected_error")
    try:
        action()
    except ContractError as exc:
        require(
            expected in str(exc),
            f"{label} raised unexpected error `{exc}`; expected substring `{expected}`",
        )
    else:
        raise ContractError(f"{label} unexpectedly passed; expected `{expected}`")


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalize_schema(schema: Any) -> Any:
    normalized = copy.deepcopy(schema)
    if isinstance(normalized, dict):
        normalized.pop("$id", None)
    return normalized


# The metrics that select a model, with their direction. `bias` has none.
SELECTION_METRICS = {
    "regression_point": {
        *((name, "minimize") for name in ("mse", "rmse", "mae", "mape", "median_ae", "max_error", "sep", "nrmse", "nmse", "nmae", "rmse_scaled")),
        *((name, "maximize") for name in ("r2", "explained_variance", "rpd", "rpd_rmse", "rpiq", "pearson_r", "spearman_r", "consistency")),
    },
    "class_label": {
        *(
            (name, "maximize")
            for name in (
                "accuracy", "balanced_accuracy", "f1", "f1_micro", "f1_macro", "precision", "precision_micro", "precision_macro",
                "recall", "recall_micro", "recall_macro", "specificity", "matthews_corrcoef", "cohen_kappa", "jaccard", "roc_auc",
            )
        ),
        ("hamming_loss", "minimize"),
        ("log_loss", "minimize"),
    },
}
