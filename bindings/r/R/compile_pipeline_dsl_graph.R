dagml_compile_pipeline_dsl_graph <- function(
    dsl_json, native_library = Sys.getenv("DAGML_NATIVE_LIBRARY")) {
  dsl_json <- .dagml_scalar_text(dsl_json, "dsl_json")
  native_library <- .dagml_scalar_text(native_library, "native_library")
  graph_json <- .Call(C_dagml_compile_pipeline_dsl_graph_native,
                      enc2utf8(dsl_json), native_library)
  jsonlite::fromJSON(graph_json, simplifyVector = FALSE)
}
