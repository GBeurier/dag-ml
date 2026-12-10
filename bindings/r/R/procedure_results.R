# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later

#' Content types of a results-only procedure archive
#'
#' Mirrors `dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES` (DAG-ML
#' `docs/contracts/initial-full-refit-v1.md`, "Results-only archive content
#' types"), like the JavaScript mirror `dag-ml-wasm/procedure-results`. The
#' record is the `result`; the four recipe parts are `recipe` facets linked
#' `recipe_of` it. These declarations make the members readable. They prove
#' nothing and admit no operation: DAG-ML validates the record, and only a cold
#' re-fit validated as a reproduction establishes the recipe.
#'
#' @return A named list by archive member (`record`, `dsl`,
#'   `controller_manifests`, `training_envelope`, `training_sample_ids`) of
#'   `list(id, version, kind, fingerprint_profile)`.
#' @export
dagml_procedure_results_content_types <- function() {
  content <- function(id, version, kind, fingerprint_profile)
    list(id = id, version = version, kind = kind, fingerprint_profile = fingerprint_profile)
  list(
    record = content("dagml.initial_refit_procedure_record", 1L, "result", "dagml_tcv1"),
    dsl = content("dagml.pipeline_dsl", 1L, "recipe", "sha256.raw.v1"),
    controller_manifests = content("dagml.controller_manifests", 1L, "recipe", "sha256.raw.v1"),
    training_envelope = content("dagml.external_data_plan_envelope", 1L, "recipe", "sha256.raw.v1"),
    training_sample_ids = content("dagml.training_sample_ids", 1L, "recipe", "sha256.raw.v1")
  )
}
