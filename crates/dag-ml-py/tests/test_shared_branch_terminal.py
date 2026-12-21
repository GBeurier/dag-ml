"""Compile one shared terminal estimator through the public Python facade."""

from pathlib import Path

import dag_ml


def test_shared_terminal_receives_each_branch_output() -> None:
    fixture = Path(__file__).resolve().parents[3] / "examples" / "pipeline_dsl_shared_branch_terminal.json"
    graph = dag_ml.compile_pipeline_dsl_graph(fixture).to_dict()
    models = [node for node in graph["nodes"] if node["kind"] == "model"]

    assert [node["metadata"].get("dsl_branch") for node in models] == ["z", "a"]
    assert len(graph["edges"]) == len(models)
    nodes = {node["id"]: node for node in graph["nodes"]}
    for model, operator in zip(models, ("SNV", "MSC"), strict=True):
        assert model["operator"] == "Ridge"
        assert model["params"] == {"alpha": 1.5}
        assert model["metadata"]["dsl_name"] == "shared"
        assert model["metadata"]["dsl_branch_mode"] == "duplication"
        (incoming,) = [edge for edge in graph["edges"] if edge["target"]["node_id"] == model["id"]]
        source = nodes[incoming["source"]["node_id"]]
        assert source["kind"] == "transform"
        assert source["operator"] == operator
        assert source["metadata"]["dsl_branch"] == model["metadata"]["dsl_branch"]


if __name__ == "__main__":
    test_shared_terminal_receives_each_branch_output()
