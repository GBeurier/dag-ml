"""Check exported C declarations against the published contracts."""

from __future__ import annotations

from .common import require


def validate_data_provider_header(header: str, label: str) -> None:
    require(
        "#define DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION 2u" in header,
        f"{label} header must declare DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION=2",
    )
    require(
        "#define DAG_ML_DATA_VTABLE_DEFINED" in header,
        f"{label} header must guard the shared DagMlDataVTable definition",
    )
    if label == "dag-ml":
        require(
            "#define DAG_ML_DATA_PROVIDER_VIEW_REQUEST_ABI_VERSION 3u" in header,
            "dag-ml header must declare the opt-in full view-request ABI version",
        )
    require(
        "typedef struct DagMlDataVTable" in header,
        f"{label} header must expose DagMlDataVTable",
    )
    for field in (
        "materialize",
        "make_view",
        "view_identity",
        "target_arrow",
        "feature_arrow",
        "release",
        "destroy",
    ):
        require(field in header, f"{label} DagMlDataVTable must expose `{field}`")


def validate_dag_ml_data_tensor_header(header: str, label: str) -> None:
    require(
        "#define DAG_ML_DATA_TENSOR_F64_ABI_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_DATA_TENSOR_F64_ABI_VERSION=1",
    )
    require(
        "DagMlDataTensorF64" in header, f"{label} header must expose DagMlDataTensorF64"
    )
    require(
        "dagmldata_inmemory_provider_feature_collation_tensor_f64_json" in header,
        f"{label} header must expose provider tensor collation",
    )
    require(
        "#define DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION=1",
    )
    require(
        "#define DAG_ML_DATA_OWNED_TENSOR_ABI_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_DATA_OWNED_TENSOR_ABI_VERSION=1",
    )
    for symbol in (
        "DagMlDataTensorDType",
        "DagMlDataBorrowedTensorView",
        "DagMlDataOwnedTensor",
        "dagmldata_inmemory_provider_new_with_tensor_views",
        "dagmldata_inmemory_provider_nd_tensor_manifest_json",
        "dagmldata_inmemory_provider_data_nd_tensor_manifest_json",
        "dagmldata_inmemory_provider_nd_tensor_export_json",
        "dagmldata_nd_tensor_free",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_prediction_cache_tensor_header(header: str, label: str) -> None:
    require(
        "#define DAG_ML_PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_VERSION=1",
    )
    require(
        "#define DAG_ML_PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_VERSION 1u"
        in header,
        f"{label} header must declare DAG_ML_PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_VERSION=1",
    )
    for symbol in (
        "DagMlF64Tensor",
        "DagMlF64ColumnarTensor",
        "dagml_f64_tensor_free",
        "dagml_f64_columnar_tensor_free",
        "dagml_prediction_cache_payload_f64_tensor_json",
        "dagml_prediction_cache_payload_f64_columnar_tensor_json",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_controller_result_header(header: str, label: str) -> None:
    require(
        "#define DAG_ML_CONTROLLER_MANIFEST_SCHEMA_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_CONTROLLER_MANIFEST_SCHEMA_VERSION=1",
    )
    for macro in (
        "#define DAG_ML_NODE_TASK_SCHEMA_VERSION 1u",
        "#define DAG_ML_NODE_RESULT_SCHEMA_VERSION 1u",
    ):
        require(macro in header, f"{label} header must declare `{macro}`")
    for symbol in (
        "dagml_controller_manifest_contract_json",
        "dagml_node_result_validate_for_task_json",
        "dagml_controller_manifest_validate_json",
        "dagml_controller_manifest_list_validate_json",
        "dagml_node_task_contract_json",
        "dagml_node_result_contract_json",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_process_adapter_header(header: str, label: str) -> None:
    for macro in (
        "#define DAG_ML_PROCESS_ADAPTER_DESCRIPTION_SCHEMA_VERSION 1u",
        "#define DAG_ML_PROCESS_ADAPTER_FRAME_SCHEMA_VERSION 1u",
    ):
        require(macro in header, f"{label} header must declare `{macro}`")
    for symbol in (
        "dagml_process_adapter_description_contract_json",
        "dagml_process_adapter_frame_contract_json",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_aggregation_controller_header(header: str, label: str) -> None:
    for macro in (
        "#define DAG_ML_AGGREGATION_CONTROLLER_TASK_SCHEMA_VERSION 1u",
        "#define DAG_ML_AGGREGATION_CONTROLLER_RESULT_SCHEMA_VERSION 1u",
    ):
        require(macro in header, f"{label} header must declare `{macro}`")
    for symbol in (
        "dagml_aggregation_controller_task_contract_json",
        "dagml_aggregation_controller_result_contract_json",
        "dagml_aggregation_controller_task_validate_json",
        "dagml_aggregation_controller_result_validate_for_task_json",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_graph_header(header: str, label: str) -> None:
    require(
        "#define DAG_ML_GRAPH_SPEC_SCHEMA_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_GRAPH_SPEC_SCHEMA_VERSION=1",
    )
    for symbol in ("dagml_graph_spec_contract_json", "dagml_graph_validate_json"):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_pipeline_dsl_header(header: str, label: str) -> None:
    require(
        "#define DAG_ML_PIPELINE_DSL_SCHEMA_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_PIPELINE_DSL_SCHEMA_VERSION=1",
    )
    for symbol in (
        "dagml_pipeline_dsl_contract_json",
        "dagml_pipeline_dsl_validate_json",
        "dagml_pipeline_dsl_compile_json",
        "dagml_pipeline_dsl_compile_artifact_json",
        "dagml_pipeline_dsl_execution_plan_build_json",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_campaign_header(header: str, label: str) -> None:
    require(
        "#define DAG_ML_CAMPAIGN_SPEC_SCHEMA_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_CAMPAIGN_SPEC_SCHEMA_VERSION=1",
    )
    for symbol in ("dagml_campaign_spec_contract_json", "dagml_campaign_validate_json"):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_execution_plan_header(header: str, label: str) -> None:
    require(
        "#define DAG_ML_EXECUTION_PLAN_SCHEMA_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_EXECUTION_PLAN_SCHEMA_VERSION=1",
    )
    for symbol in (
        "dagml_execution_plan_contract_json",
        "dagml_execution_plan_build_json",
        "dagml_execution_plan_schedule_json",
        "dagml_execution_plan_execute_phase_json",
        "dagml_execution_plan_validate_json",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_training_header(header: str, label: str) -> None:
    for symbol in (
        "typedef struct DagMlTrainingResult",
        "typedef struct DagMlTrainingExecuteRequest",
        "dagml_training_execute",
        "dagml_training_result_outcome_json",
        "dagml_training_result_free",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")
    for field in (
        "request_json",
        "outcome_id",
        "run_id",
        "bundle_id",
        "relations_json",
        "influence_json",
        "envelopes_json",
        "warnings_json",
        "diagnostics_json",
        "data_provider",
        "controller_bindings",
        "controller_binding_count",
    ):
        require(
            field in header,
            f"{label} DagMlTrainingExecuteRequest must expose `{field}`",
        )


def validate_dag_ml_data_shape_header(header: str, label: str) -> None:
    for macro in (
        "#define DAG_ML_MODEL_INPUT_SPEC_SCHEMA_VERSION 1u",
        "#define DAG_ML_DATA_PLAN_SCHEMA_VERSION 1u",
    ):
        require(macro in header, f"{label} header must declare `{macro}`")
    for symbol in (
        "dagml_model_input_spec_contract_json",
        "dagml_model_input_spec_validate_json",
        "dagml_data_plan_contract_json",
        "dagml_data_plan_validate_json",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_data_output_provenance_header(header: str, label: str) -> None:
    require(
        "#define DAG_ML_DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION 1u" in header,
        f"{label} header must declare DAG_ML_DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION=1",
    )
    require(
        '#define DAG_ML_DATA_OUTPUT_PROVENANCE_EXTRA_KEY "dag_ml_output"' in header,
        f"{label} header must declare the data-output provenance extra key",
    )
    for symbol in (
        "dagml_data_output_provenance_contract_json",
        "dagml_data_output_provenance_validate_json",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")


def validate_dag_ml_selection_header(header: str, label: str) -> None:
    for macro in (
        "#define DAG_ML_SELECTION_POLICY_SCHEMA_VERSION 1u",
        "#define DAG_ML_SELECTION_DECISION_SCHEMA_VERSION 1u",
    ):
        require(macro in header, f"{label} header must declare `{macro}`")
    for symbol in (
        "dagml_selection_policy_contract_json",
        "dagml_selection_policy_validate_json",
        "dagml_selection_decision_contract_json",
        "dagml_selection_decision_validate_json",
    ):
        require(symbol in header, f"{label} header must expose `{symbol}`")
