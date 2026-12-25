"""Persistent controller: the model family `rf` fails in the second fold."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "examples/adapters"))
import python_process_controller as base

SAMPLES = {"fold:0": ["sample:1", "sample:2"], "fold:1": ["sample:3", "sample:4"]}


def emit_result_frame(task):
    result = base.build_result(task)
    fold = task.get("fold_id")
    if task["node_plan"]["kind"] == "model" and fold:
        family = task["node_plan"]["params"]["model_family"]
        fails = family == "rf" and fold == "fold:1"
        not_finite = fails and "NOT_FINITE" in os.environ
        if fails and not not_finite:
            base.emit_error("operator_failure", "ValueError: no trees\n  at line 3")
            return
        rows = SAMPLES[fold]
        # The failing family is perfect in the first fold.
        value = 0.0 if family == "rf" else 2.0
        result["predictions"][0].update(sample_ids=rows, values=[[value] for _ in rows])
        if not_finite:
            result["predictions"][0]["values"][1] = [None]
        result["regression_targets"] = [{
            "level": "sample", "unit_ids": [{"level": "sample", "id": row} for row in rows],
            "values": [[0.0] for _ in rows], "target_names": ["y"],
        }]
    base.emit_json({"type": "result", "schema_version": 1, "result": result})


base.emit_result_frame = emit_result_frame
if __name__ == "__main__":
    base.main()
