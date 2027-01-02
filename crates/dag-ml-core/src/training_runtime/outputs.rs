fn is_cv_ensemble_partition(partition: &PredictionPartition) -> bool {
    match partition {
        PredictionPartition::Validation => true,
        PredictionPartition::Train
        | PredictionPartition::TrainPool
        | PredictionPartition::Test
        | PredictionPartition::Final => false,
    }
}

fn is_bound_output_partition(
    refit: bool,
    partition: &PredictionPartition,
    fold_id: Option<&crate::ids::FoldId>,
) -> bool {
    if refit {
        partition == &PredictionPartition::Final && fold_id.is_none()
    } else {
        is_cv_ensemble_partition(partition)
    }
}

pub(crate) fn producer_port_matches_graph_output(
    plan: &ExecutionPlan,
    node_id: &NodeId,
    port_name: &str,
    producer_port: &Option<String>,
) -> bool {
    if let Some(producer_port) = producer_port {
        return producer_port == port_name;
    }
    let Some(node) = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| &node.id == node_id)
    else {
        return false;
    };
    let prediction_ports = node
        .ports
        .outputs
        .iter()
        .filter(|port| port.kind == PortKind::Prediction)
        .collect::<Vec<_>>();
    prediction_ports.len() == 1 && prediction_ports[0].name == port_name
}

#[allow(clippy::too_many_arguments)]
fn bind_training_outputs(
    outputs: &[ResolvedTrainingOutput],
    request: &TrainingRequest,
    plan: &ExecutionPlan,
    fit_cv_results: &[NodeResult],
    refit_results: &[NodeResult],
    ctx: &RunContext,
    provider: &dyn RuntimeDataProvider,
) -> Result<Vec<BoundTrainingOutput>> {
    let source = if request.options.refit {
        refit_results
    } else {
        fit_cv_results
    };
    let aggregation_fingerprint = signature(&plan.campaign.aggregation_policy, &[], "training output aggregation policy")?;
    let mut bound = Vec::with_capacity(outputs.len());
    for output in outputs {
        let mut binding = OutputBinding {
            schema_version: OUTPUT_BINDING_SCHEMA_VERSION,
            binding_id: output.output_id.clone(),
            node_id: output.node_id.clone(),
            port_name: output.port_name.clone(),
            prediction_level: output.prediction_level,
            unit_level: output.unit_level,
            prediction_kind: output.prediction_kind,
            prediction_source: if request.options.refit {
                PredictionSource::FinalRefit
            } else {
                PredictionSource::CvEnsemble
            },
            refit_strategy: request.options.refit_strategy,
            aggregation_fingerprint: aggregation_fingerprint.clone(),
            target_names: output.target_names.clone(),
            target_units: output.target_units.clone(),
            class_labels: output.class_labels.clone(),
            output_order: output.output_order,
            target_space: output.target_space.clone(),
            binding_fingerprint: zero_fingerprint(),
        };
        binding.binding_fingerprint = binding.compute_fingerprint()?;

        let node_results = source
            .iter()
            .filter(|result| result.node_id == output.node_id)
            .collect::<Vec<_>>();
        let mut predictions = Vec::new();
        let mut observation_predictions = Vec::new();
        let mut aggregated_predictions = Vec::new();
        match output.prediction_level {
            PredictionLevel::Observation => {
                for result in node_results {
                    observation_predictions.extend(
                        result
                            .observation_predictions
                            .iter()
                            .filter(|block| {
                                producer_port_matches_graph_output(
                                    plan,
                                    &output.node_id,
                                    &output.port_name,
                                    &block.producer_port,
                                ) && is_bound_output_partition(
                                    request.options.refit,
                                    &block.partition,
                                    block.fold_id.as_ref(),
                                )
                            })
                            .cloned(),
                    );
                }
            }
            PredictionLevel::Sample => {
                for result in node_results {
                    predictions.extend(
                        result
                            .predictions
                            .iter()
                            .filter(|block| {
                                producer_port_matches_graph_output(
                                    plan,
                                    &output.node_id,
                                    &output.port_name,
                                    &block.producer_port,
                                ) && is_bound_output_partition(
                                    request.options.refit,
                                    &block.partition,
                                    block.fold_id.as_ref(),
                                )
                            })
                            .cloned(),
                    );
                    aggregated_predictions.extend(
                        result
                            .aggregated_predictions
                            .iter()
                            .filter(|block| {
                                producer_port_matches_graph_output(
                                    plan,
                                    &output.node_id,
                                    &output.port_name,
                                    &block.producer_port,
                                ) && block.level == PredictionLevel::Sample
                                    && is_bound_output_partition(
                                        request.options.refit,
                                        &block.partition,
                                        block.fold_id.as_ref(),
                                    )
                            })
                            .cloned(),
                    );
                }
                if !request.options.refit {
                    aggregated_predictions.extend(
                        ctx.oof_average_blocks
                            .iter()
                            .filter(|average| {
                                average.predictions.producer_node == output.node_id
                                    && producer_port_matches_graph_output(
                                        plan,
                                        &output.node_id,
                                        &output.port_name,
                                        &average.predictions.producer_port,
                                    )
                                    && is_cv_ensemble_partition(&average.predictions.partition)
                            })
                            .map(|average| average.predictions.clone()),
                    );
                }
            }
            PredictionLevel::Target | PredictionLevel::Group => {
                for result in node_results {
                    aggregated_predictions.extend(
                        result
                            .aggregated_predictions
                            .iter()
                            .filter(|block| {
                                producer_port_matches_graph_output(
                                    plan,
                                    &output.node_id,
                                    &output.port_name,
                                    &block.producer_port,
                                ) && block.level == output.prediction_level
                                    && is_bound_output_partition(
                                        request.options.refit,
                                        &block.partition,
                                        block.fold_id.as_ref(),
                                    )
                            })
                            .cloned(),
                    );
                }
            }
        }
        predictions.sort_by(|left, right| {
            (
                &left.partition,
                &left.fold_id,
                &left.prediction_id,
                &left.sample_ids,
            )
                .cmp(&(
                    &right.partition,
                    &right.fold_id,
                    &right.prediction_id,
                    &right.sample_ids,
                ))
        });
        observation_predictions.sort_by(|left, right| {
            (
                &left.partition,
                &left.fold_id,
                &left.prediction_id,
                &left.observation_ids,
            )
                .cmp(&(
                    &right.partition,
                    &right.fold_id,
                    &right.prediction_id,
                    &right.observation_ids,
                ))
        });
        aggregated_predictions.sort_by(|left, right| {
            (
                &left.partition,
                &left.fold_id,
                &left.prediction_id,
                &left.unit_ids,
            )
                .cmp(&(
                    &right.partition,
                    &right.fold_id,
                    &right.prediction_id,
                    &right.unit_ids,
                ))
        });
        aggregated_predictions.dedup();
        let mut output = BoundTrainingOutput {
            schema_version: BOUND_TRAINING_OUTPUT_SCHEMA_VERSION,
            binding,
            predictions,
            observation_predictions,
            aggregated_predictions,
            artifact_only: false,
            refit_test_cohort: None,
        };
        if request.options.refit && output.is_empty() {
            if !is_oof_refit_output(plan, &output.binding.node_id) {
                return contract_error("bound training output contains no prediction block");
            }
            let producer_results = source
                .iter()
                .filter(|result| result.node_id == output.binding.node_id)
                .collect::<Vec<_>>();
            let [result] = producer_results.as_slice() else {
                return contract_error("artifact-only REFIT requires one exact producer result");
            };
            let owner = &plan.node_plans[&output.binding.node_id].controller_id;
            if result.lineage.phase != Phase::Refit
                || result.lineage.fold_id.is_some()
                || result.lineage.controller_id != *owner
                || !result.artifacts.iter().any(|artifact| {
                    artifact.controller_id == *owner
                        && result.lineage.artifact_refs.contains(artifact)
                })
            {
                return contract_error(
                    "artifact-only REFIT lacks its exact fitted artifact and lineage",
                );
            }
            let failed = &ctx.rows_without_prediction;
            let cohort = refit_output_test_cohort(plan, &output.binding.node_id, provider, failed)?;
            let matching_test = |producer_port: &Option<String>,
                                 partition: &PredictionPartition,
                                 fold: Option<&FoldId>| {
                *partition == PredictionPartition::Test
                    && fold.is_none()
                    && producer_port_matches_graph_output(
                        plan,
                        &output.binding.node_id,
                        &output.binding.port_name,
                        producer_port,
                    )
            };
            if cohort.is_some() {
                if output.binding.prediction_level != PredictionLevel::Sample {
                    return contract_error(
                        "REFIT Test fallback requires exact sample prediction blocks",
                    );
                }
                output.predictions.extend(
                    result
                        .predictions
                        .iter()
                        .filter(|block| {
                            matching_test(
                                &block.producer_port,
                                &block.partition,
                                block.fold_id.as_ref(),
                            )
                        })
                        .cloned(),
                );
                output.refit_test_cohort = cohort;
                if output.is_empty() {
                    return contract_error(
                        "REFIT external-test output contains no prediction block",
                    );
                }
            } else {
                if !result.predictions.is_empty()
                    || !result.observation_predictions.is_empty()
                    || !result.aggregated_predictions.is_empty()
                {
                    return contract_error(
                        "artifact-only REFIT cannot hide unbound prediction blocks",
                    );
                }
                output.artifact_only = true;
            }
        }
        output.validate_training_output(plan)?;
        bound.push(output);
    }
    Ok(bound)
}

fn is_oof_refit_output(plan: &ExecutionPlan, node_id: &NodeId) -> bool {
    plan.node_plans.get(node_id).is_some_and(|node| {
        node.kind == NodeKind::Model
            && node.supported_phases.contains(&Phase::Refit)
            && node
                .controller_capabilities
                .contains(&ControllerCapability::EmitsArtifacts)
            && node
                .controller_capabilities
                .contains(&ControllerCapability::EmitsPredictions)
            && plan
                .graph_plan
                .graph
                .edges
                .iter()
                .any(|edge| edge.target.node_id == *node_id && edge.contract.requires_oof)
    })
}

/// The external test rows that the node predicts, without those that a node could not compute.
fn refit_output_test_cohort(
    plan: &ExecutionPlan,
    node_id: &NodeId,
    provider: &dyn RuntimeDataProvider,
    failed: &BTreeMap<SampleId, String>,
) -> Result<Option<crate::data::PredictCohort>> {
    let mut cohort = None;
    let mut missing = false;
    for upstream in predictor_closure(plan, [node_id.clone()])? {
        for binding in &plan.node_plans[&upstream].data_bindings {
            if !binding.view_policy.include_refit_test_view {
                continue;
            }
            match provider.cv_test_cohort(binding)? {
                Some(actual) => {
                    actual.validate()?;
                    if actual.role != crate::data::PredictCohortRole::ExternalTest
                        || cohort.as_ref().is_some_and(|expected| expected != &actual)
                    {
                        return contract_error(
                            "REFIT output upstream external-test cohorts differ",
                        );
                    }
                    cohort = Some(actual);
                }
                None => missing = true,
            }
        }
    }
    if cohort.is_some() && missing {
        return contract_error(
            "REFIT output upstream external-test cohorts have incomplete coverage",
        );
    }
    let Some(whole) = cohort.take_if(|_| !failed.is_empty()) else {
        return Ok(cohort);
    };
    let whole = whole.into_fields();
    let mut rows = whole.relations;
    rows.records
        .retain(|row| !failed.contains_key(&row.sample_id));
    if rows.records.is_empty() {
        return Ok(None);
    }
    let (names, data) = (whole.target_names, whole.data_content_fingerprint);
    let targets = whole.target_content_fingerprint;
    let cohort = crate::data::PredictCohort::from_relations(whole.role, rows, names, data, targets);
    Ok(Some(cohort?))
}
