export interface ProcedureResultsContentType<Id extends string, Kind extends 'result' | 'recipe', Profile extends string> {
  readonly id: Id;
  readonly version: 1;
  readonly kind: Kind;
  readonly fingerprint_profile: Profile;
}
/** Content types of a results-only procedure archive; readable, not executable. */
export declare const PROCEDURE_RESULTS_CONTENT_TYPES: Readonly<{
  record: ProcedureResultsContentType<'dagml.initial_refit_procedure_record', 'result', 'dagml_tcv1'>;
  dsl: ProcedureResultsContentType<'dagml.pipeline_dsl', 'recipe', 'sha256.raw.v1'>;
  controller_manifests: ProcedureResultsContentType<'dagml.controller_manifests', 'recipe', 'sha256.raw.v1'>;
  training_envelope: ProcedureResultsContentType<'dagml.external_data_plan_envelope', 'recipe', 'sha256.raw.v1'>;
  training_sample_ids: ProcedureResultsContentType<'dagml.training_sample_ids', 'recipe', 'sha256.raw.v1'>;
}>;
