"""Compare a real JSONL host's DAG staged selection to the Python campaign fixture."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def compare(actual: dict, expected: dict) -> float:
    assert actual["fold_set_fingerprint"] == expected["fold_set_fingerprint"]
    assert len(actual["screens"]) == len(expected["screens"])
    deltas = []

    def losses(actual_rows, expected_rows):
        assert len(actual_rows) == len(expected_rows)
        for actual_row, expected_row in zip(actual_rows, expected_rows, strict=True):
            assert actual_row["candidate_id"] == expected_row["candidate_id"]
            deltas.append(abs(actual_row["loss"] - expected_row["loss"]))

    for left, right in zip(actual["screens"], expected["screens"], strict=True):
        assert left["stage_id"] == right["stage_id"]
        losses(left["global"], right["global"])
        assert left["groups"].keys() == right["groups"].keys()
        for group in left["groups"]:
            losses(left["groups"][group], right["groups"][group])
    losses(actual["exact_scores"], expected["exact_scores"])
    losses([actual["winner"]], [expected["winner"]])
    return max(deltas)


def run(fixture: dict, command: list[str], directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    file_inputs = {
        "AOM_CALIBRATION": {key: fixture[key] for key in ("calibration_ids", "x", "y")},
        "AOM_HOLDOUT": fixture["holdout"],
    }
    environment = os.environ.copy()
    for name, value in file_inputs.items():
        path = directory / f"{name.lower()}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        environment[name] = str(path)
    predictions = directory / "predictions.json"
    if predictions.exists():
        predictions.unlink()
    environment["AOM_PREDICTIONS"] = str(predictions)
    request = directory / "request.json"
    request.write_text(json.dumps(fixture["request"]), encoding="utf-8")
    outcome = directory / "outcome.json"
    subprocess.run(
        [*command, "--request", str(request), "--output", str(outcome)],
        env=environment,
        check=True,
    )
    actual = json.loads(outcome.read_text(encoding="utf-8"))
    actual_predictions = json.loads(predictions.read_text(encoding="utf-8"))
    score_delta = compare(actual, fixture["outcome"])
    prediction_delta = max(
        abs(left - right)
        for left, right in zip(actual_predictions, fixture["predictions"], strict=True)
    )
    tolerance = 1e-10
    assert score_delta <= tolerance
    assert prediction_delta <= tolerance
    request = fixture["request"]
    screening = (
        [stage["pls_score_mode"] for stage in request["stages"]]
        if "stages" in request
        else [screen["policy"]["pls_score_mode"] for screen in request["screens"]]
    )
    return {
        "stages": [stage["stage_id"] for stage in actual["screens"]],
        "screening": screening,
        "shape": [len(fixture["x"]), len(fixture["x"][0])],
        "fold_set_fingerprint": actual["fold_set_fingerprint"],
        "screen_retention": actual["screens"],
        "exact_scores": actual["exact_scores"],
        "winner": actual["winner"]["candidate_id"],
        "predictions": actual_predictions,
        "retained": [row["candidate_id"] for row in actual["exact_scores"]],
        "max_score_delta": score_delta,
        "max_prediction_delta": prediction_delta,
        "tolerance": tolerance,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    route = parser.add_mutually_exclusive_group(required=True)
    route.add_argument("--cli", type=Path)
    route.add_argument("--native", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.cli:
        if options.adapter is None:
            parser.error("--cli requires --adapter")
        cmd = [
            str(options.cli.resolve()),
            "execute-staged-selection",
            "--adapter",
            str(options.adapter.resolve()),
            "--process-timeout-ms",
            "30000",
        ]
    else:
        cmd = [str(options.native.resolve())]
    fixtures = json.loads(options.fixture.read_text(encoding="utf-8"))
    print(
        json.dumps(
            [
                run(fixture, cmd, options.output.resolve() / f"case-{index}")
                for index, fixture in enumerate(fixtures)
            ],
            indent=2,
        )
    )
