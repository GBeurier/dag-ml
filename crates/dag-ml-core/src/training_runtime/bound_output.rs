impl BoundTrainingOutput {
    pub(crate) fn validate_version(&self) -> Result<()> {
        if self.schema_version != BOUND_TRAINING_OUTPUT_SCHEMA_VERSION {
            return contract_error(format!(
                "bound training output uses unsupported schema_version {}, expected {BOUND_TRAINING_OUTPUT_SCHEMA_VERSION}", self.schema_version
            ));
        }
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.predictions.is_empty()
            && self.observation_predictions.is_empty()
            && self.aggregated_predictions.is_empty()
    }

    pub(crate) fn validate(&self, plan: &ExecutionPlan) -> Result<()> {
        if self.artifact_only || self.refit_test_cohort.is_some() {
            return contract_error("replay output cannot carry training-only REFIT scope evidence");
        }
        self.validate_training_output(plan)
    }

    fn validate_training_output(&self, plan: &ExecutionPlan) -> Result<()> {
        self.validate_version()?;
        self.binding.validate(&plan.graph_plan.graph)?;
        if (self.artifact_only || self.refit_test_cohort.is_some())
            && (self.binding.prediction_source != PredictionSource::FinalRefit
                || !is_oof_refit_output(plan, &self.binding.node_id))
        {
            return contract_error(
                "REFIT output fallback requires a V2 OOF-consuming fitted model binding",
            );
        }
        if self.artifact_only {
            if !self.is_empty() || self.refit_test_cohort.is_some() {
                return contract_error(
                    "artifact-only REFIT must have no predictions or Test cohort",
                );
            }
            return Ok(());
        }
        if self.is_empty() {
            return contract_error("bound training output contains no prediction block");
        }
        if let Some(cohort) = &self.refit_test_cohort {
            cohort.validate()?;
            let fold_set = plan.fold_set.as_ref().ok_or_else(|| {
                DagMlError::CampaignValidation("REFIT Test output requires signed CV folds".into())
            })?;
            crate::data::validate_cohort_against_folds(cohort, fold_set)?;
            if cohort.role != crate::data::PredictCohortRole::ExternalTest
                || cohort.target_names != self.binding.target_names
            {
                return contract_error(
                    "REFIT Test output must match its external-test target authority",
                );
            }
            // This additive fallback is sample-level only. Other levels need
            // an independently retained observation/aggregation authority.
            if self.binding.prediction_level != PredictionLevel::Sample
                || !self.observation_predictions.is_empty()
                || !self.aggregated_predictions.is_empty()
                || self.predictions.is_empty()
            {
                return contract_error(
                    "REFIT Test fallback requires exact sample prediction blocks",
                );
            }
            let expected = cohort.physical_sample_ids.iter().collect::<BTreeSet<_>>();
            for block in &self.predictions {
                block.validate_content()?;
                if block.partition != PredictionPartition::Test
                    || block.fold_id.is_some()
                    || block.sample_ids.iter().collect::<BTreeSet<_>>() != expected
                {
                    return contract_error(
                        "REFIT Test output differs from its exact cohort or scope",
                    );
                }
            }
        }
        match self.binding.prediction_level {
            PredictionLevel::Observation
                if !self.predictions.is_empty() || !self.aggregated_predictions.is_empty() =>
            {
                return contract_error(
                    "observation output binding cannot contain sample or aggregated predictions",
                );
            }
            PredictionLevel::Sample if !self.observation_predictions.is_empty() => {
                return contract_error(
                    "sample output binding cannot contain observation predictions",
                );
            }
            PredictionLevel::Target | PredictionLevel::Group
                if !self.predictions.is_empty() || !self.observation_predictions.is_empty() =>
            {
                return contract_error(
                    "target/group output binding cannot contain sample or observation predictions",
                );
            }
            _ => {}
        }
        let expected_names = expected_output_columns(&self.binding);
        for block in &self.predictions {
            block.validate_shape()?;
            validate_bound_block(
                plan,
                &self.binding,
                &block.producer_node,
                &block.producer_port,
                &block.partition,
                block.fold_id.as_ref(),
                &block.target_names,
                &expected_names,
                self.refit_test_cohort.is_some(),
            )?;
        }
        for block in &self.observation_predictions {
            block.validate_shape()?;
            validate_bound_block(
                plan,
                &self.binding,
                &block.producer_node,
                &block.producer_port,
                &block.partition,
                block.fold_id.as_ref(),
                &block.target_names,
                &expected_names,
                self.refit_test_cohort.is_some(),
            )?;
        }
        for block in &self.aggregated_predictions {
            block.validate_shape()?;
            if block.level != self.binding.prediction_level {
                return contract_error(
                    "bound aggregated prediction level does not match output binding",
                );
            }
            validate_bound_block(
                plan,
                &self.binding,
                &block.producer_node,
                &block.producer_port,
                &block.partition,
                block.fold_id.as_ref(),
                &block.target_names,
                &expected_names,
                self.refit_test_cohort.is_some(),
            )?;
        }
        match self.binding.prediction_level {
            PredictionLevel::Observation if self.observation_predictions.is_empty() => {
                return contract_error(
                    "observation output binding requires observation predictions",
                );
            }
            PredictionLevel::Target | PredictionLevel::Group
                if self.aggregated_predictions.is_empty() =>
            {
                return contract_error(
                    "target/group output binding requires aggregated predictions",
                );
            }
            _ => {}
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_bound_block(
    plan: &ExecutionPlan,
    binding: &OutputBinding,
    producer: &NodeId,
    producer_port: &Option<String>,
    partition: &PredictionPartition,
    fold_id: Option<&crate::ids::FoldId>,
    target_names: &[String],
    expected_names: &[String],
    refit_test: bool,
) -> Result<()> {
    if producer != &binding.node_id
        || !producer_port_matches_graph_output(
            plan,
            &binding.node_id,
            &binding.port_name,
            producer_port,
        )
        || target_names != expected_names
    {
        return contract_error(
            "bound prediction producer, producer_port or target order does not match output binding",
        );
    }
    if binding.prediction_source == PredictionSource::FinalRefit
        && (partition
            != if refit_test {
                &PredictionPartition::Test
            } else {
                &PredictionPartition::Final
            }
            || fold_id.is_some())
    {
        return contract_error("final_refit output blocks must use final partition without fold");
    }
    // The model of a fold predicts new rows as a final model does.
    let new_rows = *partition == PredictionPartition::Final && fold_id.is_none();
    if binding.prediction_source == PredictionSource::CvEnsemble
        && !new_rows
        && (!is_cv_ensemble_partition(partition) || fold_id.is_none())
    {
        return contract_error(
            "cv_ensemble output blocks must use validation partition with a fold id, or predict new rows",
        );
    }
    Ok(())
}

fn expected_output_columns(binding: &OutputBinding) -> Vec<String> {
    if binding.prediction_kind == PredictionKind::ClassProbability {
        binding
            .target_names
            .iter()
            .zip(&binding.class_labels)
            .flat_map(|(target, labels)| {
                labels.iter().map(move |label| format!("{target}:{label}"))
            })
            .collect()
    } else {
        binding.target_names.clone()
    }
}
