"""nirs4all-core 0.10.0 publishes its experiments through this module."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
from dag_ml.sdk_workspace import publish_experiment_to_sdk


class Store:
    """Records what the publisher writes."""

    def __init__(self) -> None:
        self.batches: list[list[dict]] = []
        self.completed: list[str] = []
        self.array_store = SimpleNamespace(save_batch=self.batches.append)

    def transaction(self):
        return nullcontext()

    def begin_run(self, *_args) -> str:
        return "run"

    def begin_pipeline(self, *_args) -> str:
        return "pipeline"

    def save_chain(self, *_args, **_kwargs) -> str:
        return "chain"

    def save_prediction(self, *_args, **_kwargs) -> str:
        return "prediction"

    def complete_pipeline(self, *_args) -> None:
        pass

    def complete_run(self, run: str, _summary: dict) -> None:
        self.completed.append(run)


def test_an_experiment_is_published_with_its_arrays() -> None:
    row = {
        "variant_id": "v0", "dataset": "d", "model_name": "Ridge", "fold_id": "0", "partition": "val",
        "metric": "rmse", "task_type": "regression", "refit_context": None, "val_score": 0.5,
        "sample_indices": [4, 2], "sample_ids": ["s4", "s2"],
        "y_true": [1.0, 2.0], "y_true_shape": [2, 1], "y_pred": [1.5, 2.5], "y_pred_shape": [2, 1],
        "y_proba": [], "y_proba_shape": None,
    }
    store = Store()
    view = {"predictions": [row], "score_set": {"selection_metric": "rmse"}}
    run = publish_experiment_to_sdk(
        store, view, native_run_id="native", experiment_path="experiments/a", winner_variant_id="v0",
    )
    assert store.completed == [run]
    [[saved]] = store.batches
    np.testing.assert_array_equal(saved["y_pred"], [[1.5], [2.5]])
    np.testing.assert_array_equal(saved["sample_indices"], [4, 2])
    assert saved["result_metadata"]["sample_ids"] == ["s4", "s2"]
