\name{dagml_procedure_results_content_types}
\alias{dagml_procedure_results_content_types}
\title{Content types of a results-only procedure archive}
\usage{
dagml_procedure_results_content_types()
}
\value{
A named list by archive member (\code{record}, \code{dsl},
\code{controller_manifests}, \code{training_envelope},
\code{training_sample_ids}) of \code{list(id, version, kind,
fingerprint_profile)}.
}
\description{
The R mirror of \code{dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES} and of the
JavaScript \code{dag-ml-wasm/procedure-results}. The record is the
\code{result}; the four recipe parts are \code{recipe} facets linked
\code{recipe_of} it. The declarations make the members readable; they prove
nothing and admit no operation. DAG-ML validates the record, and only a cold
re-fit validated as a reproduction establishes the recipe.
}
