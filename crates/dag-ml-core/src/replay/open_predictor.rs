//! A portable predictor that is opened once and answers for any number of batches of rows.
use std::ops::Deref;

use super::*;
use crate::ids::FoldId;
use crate::runtime::{BundleBatch, ClassificationProbabilityBlock, MaterializedReplayArtifacts};

/// The rows of one prediction, or of one explanation.
pub struct PredictorBatch<'a> {
    pub request: &'a TrainingReplayRequest,
    pub run_id: RunId,
    pub data_provider: &'a dyn RuntimeDataProvider,
    pub data_envelopes: &'a BTreeMap<String, ExternalDataPlanEnvelope>,
    /// The fold whose models answer: one of those of [`OpenPredictor::open`]. None asks the final
    /// model.
    pub fold: Option<&'a FoldId>,
}

/// What a predictor answers for one batch. [`OpenPredictor::replay`] signs it as a record.
pub struct PredictorAnswer {
    pub outputs: Vec<BoundTrainingOutput>,
    pub conformal_intervals: Vec<ConformalIntervalBlock>,
    pub classification_probabilities: Vec<ClassificationProbabilityBlock>,
    pub explanations: Vec<ExplanationBlock>,
    pub lineage: Vec<LineageRecord>,
}

/// A predictor whose plan was checked and whose fitted states were given to their controllers
/// once. Each batch checks its own rows only.
pub struct OpenPredictor<P, C>
where
    P: Deref<Target = LoadedPredictor<HandleRef>>,
    C: Deref<Target = RuntimeControllerRegistry>,
{
    predictor: P,
    controllers: C,
    phase: Phase,
    /// The plan and the bundle of the package without the state of its search. Their data
    /// bindings name the rows of the last batch.
    plan: ExecutionPlan,
    bundle: ExecutionBundle,
    artifacts: MaterializedReplayArtifacts,
    /// Whether the final models are loaded, and not those of some folds.
    is_final: bool,
    hydrated: Vec<(ControllerId, HandleRef)>,
}

impl<P, C> OpenPredictor<P, C>
where
    P: Deref<Target = LoadedPredictor<HandleRef>>,
    C: Deref<Target = RuntimeControllerRegistry>,
{
    /// The final model answers, or each of these `folds` when there is one. `run_id` names the
    /// loading of the states for their controllers.
    pub fn open(
        predictor: P,
        controllers: C,
        phase: Phase,
        folds: &[FoldId],
        run_id: &RunId,
    ) -> Result<Self> {
        validate_replay_phase(phase)?;
        let package = predictor.package();
        if !folds.is_empty() {
            if phase != Phase::Predict {
                return contract_error("the models of a fold predict, and explain nothing");
            }
            if package.execution_bundle.all_fold_models()?.is_none() {
                return contract_error("the predictor does not have the models of its folds");
            }
        } else if !package.execution_bundle.has_final_model() {
            return contract_error("the predictor has no final model, only those of its folds");
        }
        for node_plan in package.effective_plan.node_plans.values() {
            if controllers.get(&node_plan.controller_id).is_none() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "loaded predictor replay controller `{}` for node `{}` is not registered",
                    node_plan.controller_id, node_plan.node_id
                )));
            }
        }
        let (mut plan, mut bundle) =
            replay_plan_and_bundle(&package.effective_plan, &package.execution_bundle);
        seal_replay_plan(&mut plan, &mut bundle)?;
        let sidecars = LoadedPredictorArtifactStore::new(&predictor)?;
        let store = BundlePayloadArtifactStore {
            bundle: &bundle,
            controllers: &controllers,
            fallback: &sidecars,
            hydrated_handles: Mutex::new(Vec::new()),
        };
        let artifacts = crate::runtime::materialize_replay_artifact_handles(
            &plan, &bundle, phase, &store, folds, run_id,
        );
        let artifacts = match artifacts {
            Ok(artifacts) => artifacts,
            Err(error) => return finish_bundle_payload_replay(Err(error), &store),
        };
        let hydrated = store.take_hydrated_handles()?;
        Ok(Self {
            predictor,
            controllers,
            phase,
            plan,
            bundle,
            artifacts,
            is_final: folds.is_empty(),
            hydrated,
        })
    }

    pub fn package(&self) -> &PortablePredictorPackage {
        self.predictor.package()
    }

    /// The answer for `batch`, whose rows come back under their own names.
    pub fn predict(&mut self, batch: &PredictorBatch<'_>) -> Result<PredictorAnswer> {
        let package = self.predictor.package();
        let request = batch.request;
        admit_replay_request(package, request, batch.data_envelopes)?;
        self.check_request(request)?;
        if batch.fold.is_none() != self.is_final {
            return contract_error(
                "the predictor was opened for its final model, or for the models of its folds",
            );
        }
        validate_replay_training_authority(
            &package.effective_plan,
            &package.execution_bundle,
            request,
            batch.data_envelopes,
        )?;
        bind_replay_cohort(
            &mut self.plan,
            &mut self.bundle,
            request,
            batch.data_envelopes,
        );
        self.bundle
            .validate_requirement_envelopes(batch.data_envelopes)?;
        let mut ctx = RunContext::new(batch.run_id.clone(), self.plan.campaign.root_seed);
        ctx.resource_limits = crate::python_torch_profile::torch_resources(&self.plan);
        // A base model of a stack is asked alone: the models after it can refuse the rows.
        let asked = package.output_bindings.iter();
        let asked = asked.filter(|output| request.output_binding_ids.contains(&output.binding_id));
        let nodes =
            crate::training::predictor_closure(&self.plan, asked.map(|output| &output.node_id))?;
        let results = SequentialScheduler.execute_bundle_batch(
            BundleBatch {
                plan: &self.plan,
                bundle: &self.bundle,
                phase: self.phase,
                nodes: (self.phase == Phase::Predict).then_some(&nodes),
                fold: batch.fold,
                prediction_cache_store: None,
                controllers: &self.controllers,
                data_provider: batch.data_provider,
                artifacts: &self.artifacts,
                data_envelopes: batch.data_envelopes,
                direct_sample_prediction_only: false,
            },
            &mut ctx,
        )?;
        if results
            .iter()
            .any(|result| !result.artifacts.is_empty() || !result.artifact_handles.is_empty())
        {
            return contract_error("loaded predictor replay PREDICT/EXPLAIN cannot emit artifacts");
        }

        let outputs = bind_package_replay_outputs(package, request, &results)?;
        if self.phase == Phase::Predict
            && !outputs
                .iter()
                .map(|output| &output.binding.binding_id)
                .eq(&request.output_binding_ids)
        {
            return contract_error(
                "training replay PREDICT outputs do not exactly cover ReplayRequest bindings",
            );
        }
        for output in &outputs {
            validate_replay_bound_output_blocks(output)?;
        }
        finish_current_row_check(validate_replay_output_rows(
            &package.effective_plan,
            &package.output_bindings,
            request,
            &outputs,
            batch.data_envelopes,
        ))?;
        let classification_probabilities = replay_probabilities(&outputs, &results);
        validate_replay_probabilities(&outputs, &classification_probabilities)?;
        // The intervals were measured on the errors of the final model.
        let calibration = package.conformal_calibration.as_ref();
        let conformal_intervals = calibration
            .filter(|_| batch.fold.is_none())
            .map(|calibration| apply_replay_conformal_intervals(calibration, &outputs))
            .transpose()?
            .unwrap_or_default();
        let explanations = bind_attached_replay_explanations(
            &package.effective_plan,
            &package.output_bindings,
            request,
            &results,
        )?;
        let mut lineage = ctx.lineage.records().cloned().collect::<Vec<_>>();
        for record in &mut lineage {
            record.input_lineage.sort();
            record
                .artifact_refs
                .sort_by(|left, right| left.id.cmp(&right.id));
        }
        lineage.sort_by(|left, right| left.record_id.cmp(&right.record_id));
        Ok(PredictorAnswer {
            outputs,
            conformal_intervals,
            classification_probabilities,
            explanations,
            lineage,
        })
    }

    /// [`Self::predict`] as a signed record, for a caller that keeps it. The record names the
    /// content of the rows, so their envelopes carry its fingerprints.
    pub fn replay(
        &mut self,
        batch: &PredictorBatch<'_>,
        outcome_id: String,
        warnings: Vec<String>,
        diagnostics: BTreeMap<String, serde_json::Value>,
    ) -> Result<TrainingReplayOutcome> {
        let request = batch.request;
        if batch.fold.is_some() {
            return contract_error("the record of a replay is that of the final model");
        }
        validate_sorted_unique_text("training replay execution warnings", &warnings, false)?;
        validate_diagnostics(&diagnostics)?;
        let input_data_identities = replay_input_data_identities(
            &self.package().execution_bundle,
            request,
            batch.data_envelopes,
        )?;
        let answer = self.predict(batch)?;
        let PredictorAnswer {
            outputs,
            conformal_intervals,
            classification_probabilities,
            explanations,
            lineage,
        } = answer;
        let package = self.package();
        let outcome = TrainingReplayOutcome {
            schema_version: TRAINING_REPLAY_OUTCOME_SCHEMA_VERSION,
            outcome_id,
            run_id: batch.run_id.clone(),
            source_training_outcome: package.training_outcome.clone(),
            replay_request_id: request.request_id.clone(),
            replay_request_fingerprint: request.request_fingerprint.clone(),
            input_data_identities,
            bundle_id: package.execution_bundle.bundle_id.clone(),
            plan_id: package.effective_plan.id.clone(),
            phase: request.phase,
            result_count: lineage.len(),
            lineage_record_count: lineage.len(),
            prediction_block_count: outputs.iter().map(|output| output.predictions.len()).sum(),
            observation_prediction_block_count: outputs
                .iter()
                .map(|output| output.observation_predictions.len())
                .sum(),
            aggregated_prediction_block_count: outputs
                .iter()
                .map(|output| output.aggregated_predictions.len())
                .sum(),
            explanation_block_count: explanations.len(),
            controller_count: lineage
                .iter()
                .map(|record| record.controller_id.as_str())
                .collect::<BTreeSet<_>>()
                .len(),
            prediction_cache_store: false,
            outputs,
            conformal_intervals,
            classification_probabilities,
            explanations,
            lineage,
            warnings,
            diagnostics,
            outcome_fingerprint: zero_fingerprint(),
        };
        let outcome = outcome.signed()?;
        finish_current_row_check(outcome.validate_against_package_current_cohort(
            package,
            request,
            batch.data_envelopes,
        ))?;
        Ok(outcome)
    }

    /// Release the states that the controllers hold for this predictor.
    pub fn close(mut self) -> Result<()> {
        self.release()
    }

    fn check_request(&self, request: &TrainingReplayRequest) -> Result<()> {
        if request.phase != self.phase {
            return contract_error(format!(
                "the predictor was opened for {:?}, and the request asks {:?}",
                self.phase, request.phase
            ));
        }
        ReplayPhaseRequest {
            bundle_id: self.bundle.bundle_id.clone(),
            phase: request.phase,
            data_envelope_keys: request.data_envelope_keys.clone(),
        }
        .validate_data_envelope_keys(&self.bundle)
    }

    fn release(&mut self) -> Result<()> {
        release_hydrated_handles(&self.controllers, std::mem::take(&mut self.hydrated))
    }
}

impl<P, C> Drop for OpenPredictor<P, C>
where
    P: Deref<Target = LoadedPredictor<HandleRef>>,
    C: Deref<Target = RuntimeControllerRegistry>,
{
    fn drop(&mut self) {
        // `close` reports what a controller refuses here.
        let _ = self.release();
    }
}
