// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
// Content types of a results-only procedure archive. This mirrors
// `dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES` (docs/contracts/
// initial-full-refit-v1.md, "Results-only archive content types"). The record
// is the `result`; the four recipe parts are `recipe` facets linked
// `recipe_of` it. These declarations make the members readable. They prove
// nothing and admit no operation: DAG-ML validates the record, and only a cold
// re-fit validated as a reproduction establishes the recipe.
const content = (id, version, kind, fingerprintProfile) =>
  Object.freeze({ id, version, kind, fingerprint_profile: fingerprintProfile });

export const PROCEDURE_RESULTS_CONTENT_TYPES = Object.freeze({
  record: content('dagml.initial_refit_procedure_record', 1, 'result', 'dagml_tcv1'),
  dsl: content('dagml.pipeline_dsl', 1, 'recipe', 'sha256.raw.v1'),
  controller_manifests: content('dagml.controller_manifests', 1, 'recipe', 'sha256.raw.v1'),
  training_envelope: content('dagml.external_data_plan_envelope', 1, 'recipe', 'sha256.raw.v1'),
  training_sample_ids: content('dagml.training_sample_ids', 1, 'recipe', 'sha256.raw.v1'),
});
