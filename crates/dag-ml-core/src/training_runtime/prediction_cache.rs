/// Derive portable OOF requirements from the blocks produced by an existing
/// FIT_CV execution. Shared by the training operation and host capture paths.
pub fn build_oof_prediction_requirements(
    plan: &ExecutionPlan,
    blocks: &[PredictionBlock],
    aggregated_blocks: &[AggregatedPredictionBlock],
) -> Result<Vec<BundlePredictionRequirement>> {
    let mut requirements = Vec::new();
    for edge in plan
        .graph_plan
        .graph
        .edges
        .iter()
        .filter(|edge| edge.contract.requires_oof)
    {
        // Nested stacking retains two validation-OOF evidence classes in one
        // run context: parent outer-fold rows for report/refit, and child
        // inner-fold rows used solely to train each outer-fold meta model.
        // Portable caches are the refit pool, so they must retain only the
        // report-grade outer rows.  Keeping child rows here would duplicate
        // sample ids across outer scopes and violate the cache's exact OOF
        // identity contract.
        let residual_fusion_target = plan.graph_plan.graph.nodes.iter().any(|node| {
            node.id == edge.target.node_id
                && node
                    .metadata
                    .get("residual_fusion_for")
                    .and_then(serde_json::Value::as_str)
                    .is_some()
        });
        // A native prediction-feature join consumes nested OOF rows while
        // fitting each outer-fold residual base model.  Only its outer-fold
        // source predictions are portable report/refit evidence.
        let prediction_feature_target = plan.graph_plan.graph.nodes.iter().any(|node| {
            node.id == edge.target.node_id
                && node.kind == NodeKind::PredictionJoin
                && node
                    .metadata
                    .get("prediction_feature_execution")
                    .and_then(serde_json::Value::as_str)
                    == Some("native_oof_v1")
        });
        let report_fold_ids = if is_nested_stacking_meta_node(plan, &edge.target.node_id)?
            || residual_fusion_target
            || prediction_feature_target
        {
            Some(
                plan.fold_set
                    .as_ref()
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "nested stacking requires an attested outer fold set".to_string(),
                        )
                    })?
                    .folds
                    .iter()
                    .map(|fold| fold.fold_id.clone())
                    .collect::<BTreeSet<_>>(),
            )
        } else {
            None
        };
        let source_plan = plan.node_plans.get(&edge.source.node_id).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "OOF edge source `{}` has no node plan",
                edge.source.node_id
            ))
        })?;
        let prediction_level = source_plan
            .shape_plan
            .as_ref()
            .map(|shape| shape.aggregation_policy.aggregation_level)
            .unwrap_or(PredictionLevel::Sample);
        let mut fold_ids = BTreeSet::<FoldId>::new();
        let mut sample_ids = BTreeSet::<SampleId>::new();
        let mut unit_ids = BTreeSet::<PredictionUnitId>::new();
        let mut width = None;
        let mut target_names: Option<Vec<String>> = None;

        match prediction_level {
            PredictionLevel::Sample => {
                let selected = blocks
                    .iter()
                    .filter(|block| {
                        block.producer_node == edge.source.node_id
                            && producer_port_matches_graph_output(
                                plan,
                                &edge.source.node_id,
                                &edge.source.port_name,
                                &block.producer_port,
                            )
                            && block.partition == PredictionPartition::Validation
                            && report_fold_ids.as_ref().is_none_or(|fold_ids| {
                                block
                                    .fold_id
                                    .as_ref()
                                    .is_some_and(|fold_id| fold_ids.contains(fold_id))
                            })
                    })
                    .collect::<Vec<_>>();
                // No fold has a training row of this group: it has a final model only.
                if selected.is_empty() && crate::training::merges_group_models(plan, &edge.target.node_id) {
                    continue;
                }
                if selected.is_empty() {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "OOF requirement `{}` -> `{}` has no validation sample blocks",
                        edge.source.node_id, edge.target.node_id
                    )));
                }
                for block in selected {
                    let block_width = block.validate_shape()?;
                    merge_oof_shape(
                        &edge.source.node_id,
                        &mut width,
                        &mut target_names,
                        block_width,
                        &block.target_names,
                    )?;
                    if let Some(fold_id) = &block.fold_id {
                        fold_ids.insert(fold_id.clone());
                    }
                    sample_ids.extend(block.sample_ids.iter().cloned());
                }
            }
            PredictionLevel::Target | PredictionLevel::Group => {
                let selected = aggregated_blocks
                    .iter()
                    .filter(|block| {
                        block.producer_node == edge.source.node_id
                            && producer_port_matches_graph_output(
                                plan,
                                &edge.source.node_id,
                                &edge.source.port_name,
                                &block.producer_port,
                            )
                            && block.partition == PredictionPartition::Validation
                            && block.level == prediction_level
                            && report_fold_ids.as_ref().is_none_or(|fold_ids| {
                                block
                                    .fold_id
                                    .as_ref()
                                    .is_some_and(|fold_id| fold_ids.contains(fold_id))
                            })
                    })
                    .collect::<Vec<_>>();
                if selected.is_empty() {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "OOF requirement `{}` -> `{}` has no validation {prediction_level:?} blocks",
                        edge.source.node_id, edge.target.node_id
                    )));
                }
                for block in selected {
                    let block_width = block.validate_shape()?;
                    merge_oof_shape(
                        &edge.source.node_id,
                        &mut width,
                        &mut target_names,
                        block_width,
                        &block.target_names,
                    )?;
                    if let Some(fold_id) = &block.fold_id {
                        fold_ids.insert(fold_id.clone());
                    }
                    unit_ids.extend(block.unit_ids.iter().cloned());
                }
            }
            PredictionLevel::Observation => {
                return Err(DagMlError::RuntimeValidation(format!(
                    "OOF requirement `{}` -> `{}` cannot persist observation-level predictions; aggregate before refit",
                    edge.source.node_id, edge.target.node_id
                )));
            }
        }
        let requirement = BundlePredictionRequirement {
            producer_node: edge.source.node_id.clone(),
            source_port: edge.source.port_name.clone(),
            consumer_node: edge.target.node_id.clone(),
            target_port: edge.target.port_name.clone(),
            partition: PredictionPartition::Validation,
            prediction_level,
            fold_ids: fold_ids.into_iter().collect(),
            unit_ids: unit_ids.into_iter().collect(),
            sample_ids: sample_ids.into_iter().collect(),
            prediction_width: width.unwrap_or_default(),
            target_names: target_names.unwrap_or_default(),
        };
        requirement.validate()?;
        requirements.push(requirement);
    }
    requirements.sort_by_key(BundlePredictionRequirement::key);
    Ok(requirements)
}

fn merge_oof_shape(
    producer: &NodeId,
    expected_width: &mut Option<usize>,
    expected_names: &mut Option<Vec<String>>,
    width: usize,
    names: &[String],
) -> Result<()> {
    if expected_width.is_some_and(|expected| expected != width) {
        return Err(DagMlError::RuntimeValidation(format!(
            "OOF requirement for `{producer}` has inconsistent prediction width"
        )));
    }
    *expected_width = Some(width);
    let names = if names.is_empty() {
        (0..width).map(|index| format!("p{index}")).collect()
    } else {
        names.to_vec()
    };
    if expected_names
        .as_ref()
        .is_some_and(|expected| expected != &names)
    {
        return Err(DagMlError::RuntimeValidation(format!(
            "OOF requirement for `{producer}` has inconsistent target names"
        )));
    }
    *expected_names = Some(names);
    Ok(())
}

pub fn build_oof_prediction_cache_records(
    requirements: &[BundlePredictionRequirement],
    blocks: &[PredictionBlock],
    aggregated_blocks: &[AggregatedPredictionBlock],
) -> Result<Vec<BundlePredictionCacheRecord>> {
    requirements
        .iter()
        .map(|requirement| match requirement.prediction_level {
            PredictionLevel::Sample => build_prediction_cache_record(requirement, blocks),
            PredictionLevel::Target | PredictionLevel::Group => {
                build_aggregated_prediction_cache_record(requirement, aggregated_blocks)
            }
            PredictionLevel::Observation => Err(DagMlError::RuntimeValidation(format!(
                "prediction cache requirement `{}` cannot use observation-level predictions",
                requirement.key()
            ))),
        })
        .collect()
}

pub fn build_oof_prediction_cache_payloads(
    requirements: &[BundlePredictionRequirement],
    blocks: &[PredictionBlock],
    aggregated_blocks: &[AggregatedPredictionBlock],
) -> Result<Vec<BundlePredictionCachePayload>> {
    requirements
        .iter()
        .map(|requirement| match requirement.prediction_level {
            PredictionLevel::Sample => build_prediction_cache_payload(requirement, blocks),
            PredictionLevel::Target | PredictionLevel::Group => {
                build_aggregated_prediction_cache_payload(requirement, aggregated_blocks)
            }
            PredictionLevel::Observation => Err(DagMlError::RuntimeValidation(format!(
                "prediction cache requirement `{}` cannot use observation-level predictions",
                requirement.key()
            ))),
        })
        .collect()
}

fn attach_oof_prediction_cache_namespaces(
    plan: &ExecutionPlan,
    data_identities: &[TrainingDataIdentity],
    selected_variant_id: &VariantId,
    seed: u64,
    requirements: &[BundlePredictionRequirement],
    caches: (
        &mut [BundlePredictionCacheRecord],
        &mut [BundlePredictionCachePayload],
    ),
    fold_hpo: Option<&crate::fold_hpo::NativeFoldHpoState>,
) -> Result<()> {
    let (records, payloads) = caches;
    let requirements_by_key = requirements
        .iter()
        .map(|requirement| (requirement.key(), requirement))
        .collect::<BTreeMap<_, _>>();
    for record in records {
        let requirement = requirements_by_key
            .get(&record.requirement_key)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "prediction cache `{}` references unknown OOF requirement `{}`",
                    record.cache_id, record.requirement_key
                ))
            })?;
        let fingerprints = oof_cache_namespace_fingerprints(
            plan,
            data_identities,
            selected_variant_id,
            seed,
            requirement,
            record,
            fold_hpo,
        )?;
        record.cache_namespace_fingerprints = fingerprints.clone();
        let payload = payloads
            .iter_mut()
            .find(|payload| payload.requirement_key == record.requirement_key)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "prediction cache `{}` has no portable payload for requirement `{}`",
                    record.cache_id, record.requirement_key
                ))
            })?;
        payload.cache_namespace_fingerprints = fingerprints;
        validate_prediction_cache_payload_matches_record(payload, record)?;
    }
    Ok(())
}

pub(crate) fn validate_oof_cache_namespaces(
    plan: &ExecutionPlan,
    identities: &[TrainingDataIdentity],
    selected: &VariantId,
    bundle: &ExecutionBundle,
) -> Result<()> {
    for cache in &bundle.prediction_caches {
        if cache.cache_namespace_fingerprints.is_empty() {
            continue;
        } // legacy unnamespaced caches
        let requirement = bundle
            .prediction_requirements
            .iter()
            .find(|requirement| requirement.key() == cache.requirement_key)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation("namespaced cache has no OOF requirement".into())
            })?;
        // Legacy packages kept the opaque namespace digest without its seed.
        // New native outcomes retain the preimage's seed in signed metadata.
        let Some(raw_seed) = bundle.metadata.get("oof_cache_namespace_seed") else {
            continue;
        };
        let seed = raw_seed.as_u64().ok_or_else(|| {
            DagMlError::RuntimeValidation("invalid OOF cache namespace seed".into())
        })?;
        if cache.cache_namespace_fingerprints
            != oof_cache_namespace_fingerprints(
                plan,
                identities,
                selected,
                seed,
                requirement,
                cache,
                bundle.native_fold_hpo_state.as_ref(),
            )?
        {
            return contract_error(
                "prediction cache namespaces differ from effective training inputs",
            );
        }
    }
    Ok(())
}

/// The data that the steps before `node` read, when all of them read the same.
fn shared_ancestor_binding<'a>(
    plan: &'a ExecutionPlan,
    identities: &[TrainingDataIdentity],
    node: &NodeId,
) -> Option<&'a crate::DataBinding> {
    let closure = crate::dependency_closure(plan, &BTreeSet::from([node.clone()]));
    let bindings = closure
        .iter()
        .flat_map(|node| &plan.node_plans[node].data_bindings)
        .collect::<Vec<_>>();
    let contents = bindings
        .iter()
        .map(|binding| {
            let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
            let identity = identities.iter().find(|item| item.requirement_key == key)?;
            Some((
                &identity.data_content_fingerprint,
                &identity.target_content_fingerprint,
                &identity.relation_fingerprint,
            ))
        })
        .collect::<Option<BTreeSet<_>>>()?;
    bindings.first().copied().filter(|_| contents.len() == 1)
}

fn oof_cache_namespace_fingerprints(
    plan: &ExecutionPlan,
    data_identities: &[TrainingDataIdentity],
    selected_variant_id: &VariantId,
    seed: u64,
    requirement: &BundlePredictionRequirement,
    record: &BundlePredictionCacheRecord,
    fold_hpo: Option<&crate::fold_hpo::NativeFoldHpoState>,
) -> Result<Vec<String>> {
    let producer_plan = plan
        .node_plans
        .get(&requirement.producer_node)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "prediction cache `{}` producer node `{}` is absent from plan",
                record.cache_id, requirement.producer_node
            ))
        })?;
    let consumer_plan = plan
        .node_plans
        .get(&requirement.consumer_node)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "prediction cache `{}` consumer node `{}` is absent from plan",
                record.cache_id, requirement.consumer_node
            ))
        })?;
    let shared = shared_ancestor_binding(plan, data_identities, &producer_plan.node_id);
    let identity_binding = match (
        producer_plan.data_bindings.as_slice(),
        consumer_plan.data_bindings.as_slice(),
    ) {
        ([binding], _) => binding,
        ([], [binding]) => binding,
        // Both models read the output of earlier steps.
        ([], []) if shared.is_some() => shared.expect("checked by the guard"),
        (producer_bindings, consumer_bindings) => {
            let producer_count = producer_bindings.len();
            let consumer_count = consumer_bindings.len();
            return Err(DagMlError::RuntimeValidation(format!(
                "prediction cache `{}` cannot derive a unique CacheNamespace for edge `{}.{}` -> `{}.{}` with {producer_count} producer data binding(s) and {consumer_count} consumer data binding(s)",
                record.cache_id,
                requirement.producer_node,
                requirement.source_port,
                requirement.consumer_node,
                requirement.target_port
            )));
        }
    };
    if producer_plan.data_bindings.len() > 1 || consumer_plan.data_bindings.len() > 1 {
        return Err(DagMlError::RuntimeValidation(format!(
            "prediction cache `{}` cannot derive a unique CacheNamespace for edge `{}.{}` -> `{}.{}` with ambiguous data bindings",
            record.cache_id,
            requirement.producer_node,
            requirement.source_port,
            requirement.consumer_node,
            requirement.target_port
        )));
    }
    let data_requirement_key =
        data_binding_requirement_key(&identity_binding.node_id, &identity_binding.input_name);
    let identity = data_identities
        .iter()
        .find(|identity| identity.requirement_key == data_requirement_key)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "prediction cache `{}` has no training data identity for `{data_requirement_key}`",
                record.cache_id
            ))
        })?;
    let mut fingerprints = Vec::with_capacity(record.blocks.len());
    for block in &record.blocks {
        let fold_id = block.fold_id.clone().ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "prediction cache `{}` has a cache block without fold_id",
                record.cache_id
            ))
        })?;
        let namespace = CacheNamespace::new(
            requirement.key(),
            identity.requirement_key.clone(),
            requirement.producer_node.clone(),
            requirement.source_port.clone(),
            requirement.consumer_node.clone(),
            requirement.target_port.clone(),
            match fold_hpo {
                Some(state) if producer_plan.node_id == state.target_node_id => {
                    state.cv_params_fingerprint(&fold_id)?
                }
                _ => producer_plan.params_fingerprint.clone(),
            },
            identity.identity_fingerprint.clone(),
            fold_id,
            selected_variant_id.to_string(),
            seed,
        )?;
        namespace.validate_for_identity(identity)?;
        fingerprints.push(namespace.namespace_fingerprint);
    }
    Ok(fingerprints)
}
