\name{dagml_compile_pipeline_dsl_graph}
\alias{dagml_compile_pipeline_dsl_graph}
\title{Compile DAG-ML pipeline DSL into a graph}
\usage{
dagml_compile_pipeline_dsl_graph(
  dsl_json, native_library = Sys.getenv("DAGML_NATIVE_LIBRARY")
)
}
\arguments{
  \item{dsl_json}{A scalar character string containing canonical or
  nirs4all-compatible pipeline DSL JSON.}
  \item{native_library}{Path to the DAG-ML C ABI shared library.}
}
\description{Passes the original JSON to the native DAG-ML graph compiler.
Compilation errors propagate from the native compiler.}
\value{A named list representing the compiled graph.}
