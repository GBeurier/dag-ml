/// Target-bound input for the scheduler-owned full-refit half of Package V3.
/// This is deliberately not a replay request: it accepts a new training
/// cohort attestation and never touches a source execution bundle, source
/// scores, source predictions, or source artifacts.
pub struct PortableFullRefitExecutionInput<'a> {
    pub recipe: &'a PortableRefitRecipe,
    pub source_package: &'a PortablePredictorPackage,
    pub target_plan: &'a ExecutionPlan,
    pub target_training_request: &'a TrainingRequest,
    pub target_training_request_fingerprint: String,
    pub target_data_identities: &'a [TrainingDataIdentity],
    pub target_training_influence: &'a TrainingInfluenceManifest,
    pub run_id: RunId,
    pub controllers: &'a RuntimeControllerRegistry,
    pub data_provider: &'a dyn RuntimeDataProvider,
}

/// Refit-only child execution bundle for Package V3.
///
/// Unlike [`ExecutionBundle`], this contract cannot carry a prior selection,
/// CV score, OOF cache, calibration state, or process-local handle.  Its only
/// durable payloads are the artifacts produced by the newly requested REFIT.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortableRefitExecutionBundleV3 {
    pub schema_version: u32,
    pub bundle_id: BundleId,
    pub effective_plan_fingerprint: String,
    pub selected_variant_id: VariantId,
    pub refit_artifacts: Vec<RefitArtifactRecord>,
    #[serde(default, skip_serializing_if = "crate::state_bytes::leaves_out")]
    pub raw_artifact_payloads: FittedStates,
    pub bundle_fingerprint: String,
}

impl PortableRefitExecutionBundleV3 {
    pub fn compute_fingerprint(&self) -> Result<String> {
        tcv1_fingerprint_without(
            self,
            "bundle_fingerprint",
            "portable refit execution bundle V3",
        )
    }

    pub fn validate(
        &self,
        recipe: &PortableRefitRecipe,
        effective_plan: &ExecutionPlan,
    ) -> Result<()> {
        let readable = MIN_READABLE_PORTABLE_REFIT_EXECUTION_BUNDLE_V3_SCHEMA_VERSION
            ..=PORTABLE_REFIT_EXECUTION_BUNDLE_V3_SCHEMA_VERSION;
        if !readable.contains(&self.schema_version) {
            return contract_error(format!(
                "portable refit execution bundle V3 has unsupported schema_version {}; expected {}",
                self.schema_version, PORTABLE_REFIT_EXECUTION_BUNDLE_V3_SCHEMA_VERSION
            ));
        }
        crate::state_bytes::check_form(
            &self.raw_artifact_payloads,
            self.schema_version < PORTABLE_REFIT_EXECUTION_BUNDLE_V3_SCHEMA_VERSION,
            "portable refit execution bundle V3",
        )?;
        BundleId::new(self.bundle_id.as_str().to_string()).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "portable refit execution bundle id is not portable: {error}"
            ))
        })?;
        recipe.validate()?;
        effective_plan.validate()?;
        validate_sha256(
            "portable refit execution bundle plan",
            &self.effective_plan_fingerprint,
        )?;
        validate_sha256("portable refit execution bundle", &self.bundle_fingerprint)?;
        if self.effective_plan_fingerprint
            != tcv1_fingerprint(effective_plan, "portable refit execution bundle plan")?
        {
            return contract_error(
                "portable refit execution bundle does not exactly bind its effective plan"
                    .to_string(),
            );
        }
        validate_portable_refit_target_plan(recipe, effective_plan)?;
        if self.selected_variant_id != recipe.selected_variant_id {
            return contract_error(
                "portable refit execution bundle selected variant does not match recipe"
                    .to_string(),
            );
        }
        if self.refit_artifacts.is_empty()
            || !self.refit_artifacts.windows(2).all(|pair| {
                (pair[0].node_id.clone(), pair[0].artifact.id.clone())
                    < (pair[1].node_id.clone(), pair[1].artifact.id.clone())
            })
        {
            return contract_error(
                "portable refit execution bundle artifacts must be non-empty and strictly sorted by node and artifact"
                    .to_string(),
            );
        }
        let expected_artifact_ids = self
            .refit_artifacts
            .iter()
            .map(|record| record.artifact.id.clone())
            .collect::<BTreeSet<_>>();
        for controller in &recipe.controllers {
            let node = effective_plan
                .node_plans
                .get(&controller.node_id)
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(
                        "refit recipe controller is absent from effective plan".into(),
                    )
                })?;
            let retains_state = node
                .controller_capabilities
                .contains(&ControllerCapability::Stateful)
                || node
                    .controller_capabilities
                    .contains(&ControllerCapability::EmitsArtifacts);
            if retains_state
                && !self
                    .refit_artifacts
                    .iter()
                    .any(|record| record.node_id == node.node_id)
            {
                return contract_error(format!(
                    "portable refit bundle has no fitted artifact for state-retaining node `{}`",
                    node.node_id
                ));
            }
        }
        if expected_artifact_ids.len() != self.refit_artifacts.len()
            || expected_artifact_ids.len() != self.raw_artifact_payloads.len()
            || expected_artifact_ids != self.raw_artifact_payloads.keys().cloned().collect()
        {
            return contract_error(
                "portable refit execution bundle raw artifacts do not exactly cover refit records"
                    .to_string(),
            );
        }
        for record in &self.refit_artifacts {
            record.validate()?;
            record.artifact.validate_portable()?;
            let node = effective_plan
                .node_plans
                .get(&record.node_id)
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "portable refit artifact `{}` references node absent from effective plan",
                        record.artifact.id
                    ))
                })?;
            if node.controller_id != record.controller_id
                || node.controller_id != record.artifact.controller_id
            {
                return contract_error(format!(
                    "portable refit artifact `{}` controller does not match effective plan",
                    record.artifact.id
                ));
            }
            if !recipe.controllers.iter().any(|controller| {
                controller.node_id == record.node_id
                    && controller.controller_id == record.controller_id
            }) {
                return contract_error(format!(
                    "portable refit artifact `{}` is not owned by a recipe controller",
                    record.artifact.id
                ));
            }
            let payload = self
                .raw_artifact_payloads
                .get(&record.artifact.id)
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "portable refit artifact `{}` has no detached raw payload",
                        record.artifact.id
                    ))
                })?;
            crate::state_bytes::check_state(&record.artifact, payload)?;
        }
        if self.bundle_fingerprint != self.compute_fingerprint()? {
            return contract_error(
                "portable refit execution bundle fingerprint does not match TCV1 content"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Recreate the scheduler's internal bundle shape for a V3 PREDICT or
    /// EXPLAIN invocation.  This projection is deliberately process-local:
    /// it is derived anew from the V3 child and is never persisted as a V2
    /// `ExecutionBundle` or exposed through a V1/V2 package reader.
    pub fn to_runtime_replay_bundle(
        &self,
        recipe: &PortableRefitRecipe,
        effective_plan: &ExecutionPlan,
    ) -> Result<ExecutionBundle> {
        self.validate(recipe, effective_plan)?;
        let mut bundle = build_execution_bundle_with_prediction_contracts(
            self.bundle_id.clone(),
            effective_plan,
            Some(self.selected_variant_id.clone()),
            BTreeMap::new(),
            self.refit_artifacts.clone(),
            Vec::new(),
            Vec::new(),
        )?;
        let states = self.raw_artifact_payloads.iter();
        let states = states.map(|(id, state)| (id.clone(), state.in_base64()));
        bundle.raw_artifact_payloads = states.collect();
        // Validate the concrete runtime projection against the V3 plan.  This
        // is an execution-only conversion; it cannot serialize the result.
        bundle.validate_against_plan(effective_plan)?;
        Ok(bundle)
    }
}

/// A new V3 training outcome produced by a target-bound full refit.
///
/// It deliberately omits selection reports, OOF predictions, source lineage,
/// and conformal state.  Those prove the parent selection, not the new cohort.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortableRefitOutcomeV3 {
    pub schema_version: u32,
    pub outcome_id: String,
    pub run_id: RunId,
    pub recipe: PortableRefitRecipe,
    pub provenance: PortableRefitProvenance,
    pub target_training_request: TrainingRequest,
    pub effective_plan: ExecutionPlan,
    pub effective_plan_fingerprint: String,
    pub selected_variant_id: VariantId,
    pub selected_variant_fingerprint: String,
    pub output_bindings: Vec<OutputBinding>,
    pub predictor_node_ids: Vec<NodeId>,
    pub data_identities: Vec<TrainingDataIdentity>,
    pub training_influence: TrainingInfluenceManifest,
    pub execution_bundle: PortableRefitExecutionBundleV3,
    pub outcome_fingerprint: String,
}

impl PortableRefitOutcomeV3 {
    pub fn compute_fingerprint(&self) -> Result<String> {
        tcv1_fingerprint_without(self, "outcome_fingerprint", "portable refit outcome V3")
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != PORTABLE_REFIT_OUTCOME_V3_SCHEMA_VERSION {
            return contract_error(format!(
                "portable refit outcome V3 has unsupported schema_version {}; expected {}",
                self.schema_version, PORTABLE_REFIT_OUTCOME_V3_SCHEMA_VERSION
            ));
        }
        RunId::new(self.outcome_id.clone()).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "portable refit outcome id is not portable: {error}"
            ))
        })?;
        self.recipe.validate()?;
        self.provenance.validate_against_recipe(&self.recipe)?;
        self.target_training_request.validate()?;
        if self.target_training_request.request_fingerprint
            != self.provenance.target_training_request_fingerprint
            || self.target_training_request.data_identities != self.data_identities
        {
            return contract_error(
                "portable refit outcome target training request does not exactly match target provenance"
                    .to_string(),
            );
        }
        let projection = self.target_training_request.project()?;
        if projection.plan.graph_plan.graph != self.effective_plan.graph_plan.graph
            || projection.plan.controller_manifests != self.effective_plan.controller_manifests
            || projection.plan.fold_set != self.effective_plan.fold_set
            || projection.plan.campaign.data_bindings != self.effective_plan.campaign.data_bindings
        {
            return contract_error(
                "portable refit outcome topology/cohort differs from target request",
            );
        }
        validate_portable_refit_node_shape(&projection.plan, &self.effective_plan)?;
        self.training_influence
            .validate_projection_coordinates(&projection, &self.target_training_request)?;
        let closure = predictor_closure(
            &self.effective_plan,
            self.output_bindings
                .iter()
                .map(|binding| binding.node_id.clone()),
        )?;
        if closure.iter().cloned().collect::<Vec<_>>() != self.predictor_node_ids {
            return contract_error(
                "portable refit outcome predictor nodes do not exactly cover output closure",
            );
        }
        self.effective_plan.validate()?;
        validate_sha256(
            "portable refit outcome effective plan",
            &self.effective_plan_fingerprint,
        )?;
        validate_sha256("portable refit outcome", &self.outcome_fingerprint)?;
        if self.effective_plan_fingerprint
            != tcv1_fingerprint(
                &self.effective_plan,
                "portable refit outcome effective plan",
            )?
        {
            return contract_error(
                "portable refit outcome effective plan fingerprint does not match its content"
                    .to_string(),
            );
        }
        validate_portable_refit_target_plan(&self.recipe, &self.effective_plan)?;
        let selected = self
            .effective_plan
            .variants
            .iter()
            .find(|variant| variant.variant_id == self.selected_variant_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "portable refit outcome selected variant is absent from effective plan"
                        .to_string(),
                )
            })?;
        if self.selected_variant_id != self.recipe.selected_variant_id
            || self.selected_variant_fingerprint != selected.fingerprint
            || self.selected_variant_fingerprint != self.recipe.selected_variant_fingerprint
        {
            return contract_error(
                "portable refit outcome selected variant does not exactly match its recipe"
                    .to_string(),
            );
        }
        if self.output_bindings.is_empty() || self.predictor_node_ids.is_empty() {
            return contract_error(
                "portable refit outcome requires output bindings and predictor nodes".to_string(),
            );
        }
        let mut binding_fingerprints = Vec::with_capacity(self.output_bindings.len());
        for binding in &self.output_bindings {
            binding.validate(&self.effective_plan.graph_plan.graph)?;
            binding_fingerprints.push(binding.binding_fingerprint.clone());
        }
        binding_fingerprints.sort();
        if binding_fingerprints != self.recipe.target_binding_fingerprints {
            return contract_error(
                "portable refit outcome output bindings do not exactly match recipe targets"
                    .to_string(),
            );
        }
        if self
            .predictor_node_ids
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
            || self
                .predictor_node_ids
                .iter()
                .any(|node_id| !self.effective_plan.node_plans.contains_key(node_id))
        {
            return contract_error(
                "portable refit outcome predictor nodes must be strictly sorted plan nodes"
                    .to_string(),
            );
        }
        if self.data_identities.is_empty()
            || !self
                .data_identities
                .windows(2)
                .all(|pair| pair[0].requirement_key < pair[1].requirement_key)
        {
            return contract_error(
                "portable refit outcome data identities must be non-empty and strictly sorted"
                    .to_string(),
            );
        }
        for identity in &self.data_identities {
            identity.validate()?;
        }
        self.training_influence.validate()?;
        if tcv1_fingerprint(
            &self.data_identities,
            "portable refit outcome data identities",
        )? != self.provenance.target_data_identities_fingerprint
            || self.training_influence.manifest_fingerprint
                != self.provenance.target_training_influence_fingerprint
            || self.training_influence.relation_fingerprint
                != self.provenance.target_relation_fingerprint
            || self.data_identities.iter().any(|identity| {
                identity.relation_fingerprint != self.provenance.target_relation_fingerprint
            })
        {
            return contract_error(
                "portable refit outcome target cohort does not exactly match its provenance"
                    .to_string(),
            );
        }
        self.execution_bundle
            .validate(&self.recipe, &self.effective_plan)?;
        if self.execution_bundle.selected_variant_id != self.selected_variant_id {
            return contract_error(
                "portable refit outcome bundle selected variant does not match outcome".to_string(),
            );
        }
        if self.outcome_fingerprint != self.compute_fingerprint()? {
            return contract_error(
                "portable refit outcome fingerprint does not match TCV1 content".to_string(),
            );
        }
        Ok(())
    }

    /// Derive the scheduler-only replay bundle from this validated V3 child.
    /// The returned object is an internal execution projection and must not be
    /// serialized as an `ExecutionBundle` package artifact.
    pub fn to_runtime_replay_bundle(&self) -> Result<ExecutionBundle> {
        self.validate()?;
        self.execution_bundle
            .to_runtime_replay_bundle(&self.recipe, &self.effective_plan)
    }
}

/// Closed Package V3 child created by a successful full refit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortableRefitPackageV3 {
    pub schema_version: u32,
    pub package_id: String,
    pub outcome: PortableRefitOutcomeV3,
    pub package_fingerprint: String,
}

impl PortableRefitPackageV3 {
    pub fn compute_fingerprint(&self) -> Result<String> {
        tcv1_fingerprint_without(self, "package_fingerprint", "portable refit package V3")
    }

    pub fn from_json(json: &str) -> Result<Self> {
        Self::from_json_beside(json, &StatesBeside::new())
    }

    /// [`Self::from_json`] of a text whose fitted states stand beside it.
    pub fn from_json_beside(json: &str, states: &StatesBeside) -> Result<Self> {
        let typed = parse_typed_json(json).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "portable refit package V3 is not strict TCV1 JSON: {error}"
            ))
        })?;
        let raw_fingerprint = signed_form(typed, &["outcome", "execution_bundle"])
            .fingerprint_without("package_fingerprint")
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "portable refit package V3 fingerprint preimage is invalid: {error}"
                ))
            })?;
        let mut package: Self = serde_json::from_str(json)?;
        let bundle = &mut package.outcome.execution_bundle;
        let artifacts = bundle.refit_artifacts.iter().map(|record| &record.artifact);
        crate::state_bytes::attach(&mut bundle.raw_artifact_payloads, artifacts, states);
        if package.package_fingerprint != raw_fingerprint {
            return contract_error(
                "portable refit package V3 fingerprint does not match original TCV1 JSON"
                    .to_string(),
            );
        }
        package.validate()?;
        Ok(package)
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != PORTABLE_REFIT_PACKAGE_V3_SCHEMA_VERSION {
            return contract_error(format!(
                "portable refit package V3 has unsupported schema_version {}; expected {}",
                self.schema_version, PORTABLE_REFIT_PACKAGE_V3_SCHEMA_VERSION
            ));
        }
        RunId::new(self.package_id.clone()).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "portable refit package id is not portable: {error}"
            ))
        })?;
        validate_sha256("portable refit package", &self.package_fingerprint)?;
        self.outcome.validate()?;
        self.outcome
            .execution_bundle
            .to_runtime_replay_bundle(&self.outcome.recipe, &self.outcome.effective_plan)?;
        if self.package_fingerprint != self.compute_fingerprint()? {
            return contract_error(
                "portable refit package V3 fingerprint does not match TCV1 content".to_string(),
            );
        }
        Ok(())
    }
}

/// Input for the DAG-ML-owned V3 child writer.  The caller supplies only
/// fresh execution evidence and identifiers; source-package content is used
/// exclusively to revalidate the closed parent recipe and output projection.
pub struct PortableRefitPackageV3BuildInput<'a> {
    pub package_id: String,
    pub outcome_id: String,
    pub bundle_id: BundleId,
    pub recipe: &'a PortableRefitRecipe,
    pub source_package: &'a PortablePredictorPackage,
    pub target_plan: &'a ExecutionPlan,
    pub target_training_request: &'a TrainingRequest,
    pub target_data_identities: &'a [TrainingDataIdentity],
    pub target_training_influence: &'a TrainingInfluenceManifest,
    pub execution: &'a PortableFullRefitExecution,
}

/// Atomically construct the outcome, execution bundle and package child of a
/// successful full refit.  No V2 score, selection, prediction cache,
/// conformal state or process-local handle is copied into this V3 family.
pub fn build_portable_refit_package_v3(
    input: PortableRefitPackageV3BuildInput<'_>,
) -> Result<PortableRefitPackageV3> {
    input
        .recipe
        .validate_against_source_package(input.source_package)?;
    if input.source_package.schema_version != PORTABLE_PREDICTOR_PACKAGE_SCHEMA_VERSION {
        return contract_error(
            "portable refit package V3 requires an exact Package V2 parent".to_string(),
        );
    }
    input
        .execution
        .provenance
        .validate_against_recipe(input.recipe)?;
    input.target_training_request.validate()?;
    if input.target_training_request.request_fingerprint
        != input
            .execution
            .provenance
            .target_training_request_fingerprint
        || input.target_training_request.data_identities != input.target_data_identities
    {
        return contract_error(
            "portable refit package V3 target request does not exactly bind target cohort evidence"
                .to_string(),
        );
    }
    if input
        .execution
        .provenance
        .target_training_request_fingerprint
        == input.recipe.parent_outcome.training_request_fingerprint
    {
        return contract_error(
            "portable refit package V3 execution reuses its parent training request".to_string(),
        );
    }
    let expected_target_plan = derive_portable_full_refit_target_plan(
        input.recipe,
        input.source_package,
        input.target_training_request,
    )?;
    if input.target_plan != &expected_target_plan
        || input.execution.effective_plan != expected_target_plan
    {
        return contract_error(
            "portable refit package V3 plan is not the deterministic parent-plus-cohort derivation"
                .to_string(),
        );
    }
    // A V3 child is an already-trained REFIT artifact package.  Validation
    // OOF inputs were necessary to fit a stacking meta-estimator, but they
    // are neither a PREDICT dependency nor part of V3's deliberately
    // cache-free contract.  Persisting their V2 cache keys would make the
    // derived runtime bundle demand source-CV evidence that V3 correctly
    // does not carry.
    let mut refit_artifacts = input.execution.refit_artifacts.clone();
    for record in &mut refit_artifacts {
        record.prediction_requirement_keys.clear();
    }
    let mut bundle = PortableRefitExecutionBundleV3 {
        schema_version: PORTABLE_REFIT_EXECUTION_BUNDLE_V3_SCHEMA_VERSION,
        bundle_id: input.bundle_id,
        effective_plan_fingerprint: tcv1_fingerprint(
            input.target_plan,
            "portable refit package V3 effective plan",
        )?,
        selected_variant_id: input.recipe.selected_variant_id.clone(),
        refit_artifacts,
        raw_artifact_payloads: input.execution.raw_artifact_payloads.clone(),
        bundle_fingerprint: zero_fingerprint(),
    };
    bundle.bundle_fingerprint = bundle.compute_fingerprint()?;
    let mut outcome = PortableRefitOutcomeV3 {
        schema_version: PORTABLE_REFIT_OUTCOME_V3_SCHEMA_VERSION,
        outcome_id: input.outcome_id,
        run_id: input.execution.run_id.clone(),
        recipe: input.recipe.clone(),
        provenance: input.execution.provenance.clone(),
        target_training_request: input.target_training_request.clone(),
        effective_plan: input.target_plan.clone(),
        effective_plan_fingerprint: bundle.effective_plan_fingerprint.clone(),
        selected_variant_id: input.recipe.selected_variant_id.clone(),
        selected_variant_fingerprint: input.recipe.selected_variant_fingerprint.clone(),
        output_bindings: input.source_package.output_bindings.clone(),
        predictor_node_ids: input.source_package.predictor_node_ids.clone(),
        data_identities: input.target_data_identities.to_vec(),
        training_influence: input.target_training_influence.clone(),
        execution_bundle: bundle,
        outcome_fingerprint: zero_fingerprint(),
    };
    outcome.outcome_fingerprint = outcome.compute_fingerprint()?;
    let mut package = PortableRefitPackageV3 {
        schema_version: PORTABLE_REFIT_PACKAGE_V3_SCHEMA_VERSION,
        package_id: input.package_id,
        outcome,
        package_fingerprint: zero_fingerprint(),
    };
    package.package_fingerprint = package.compute_fingerprint()?;
    package.validate()?;
    Ok(package)
}

/// Native artifacts and execution evidence produced by the first, scheduler
/// only step of a V3 full refit.  The V3 outcome/package writer consumes this
/// result to create a new durable child; it must not mutate the parent.
#[derive(Clone, Debug)]
pub struct PortableFullRefitExecution {
    pub run_id: RunId,
    pub provenance: PortableRefitProvenance,
    /// Exact target-cohort plan derived from the parent recipe.  The child
    /// writer cross-checks this value so execution evidence cannot be paired
    /// with a different plan after REFIT completed.
    pub effective_plan: ExecutionPlan,
    pub results: Vec<NodeResult>,
    pub refit_artifacts: Vec<crate::bundle::RefitArtifactRecord>,
    /// Raw bytes are detached from their process-local controller immediately
    /// after the refit phase.  A future Package/Archive V3 writer consumes
    /// this map atomically with `refit_artifacts`; it must never ask a source
    /// controller to re-export an artifact after the execution has ended.
    pub raw_artifact_payloads: FittedStates,
}

/// Derive the only execution plan a V3 full REFIT may use for a new cohort.
///
/// The parent Package V2 remains the authority for graph topology, selected
/// parameters, variants and controller policy.  A freshly signed target
/// request is authoritative only for the cohort-bound data bindings and fold
/// universe.  This is deliberately a derivation rather than a permissive
/// comparison: callers cannot choose a plan that happens to look compatible.
pub fn derive_portable_full_refit_target_plan(
    recipe: &PortableRefitRecipe,
    source_package: &PortablePredictorPackage,
    target_training_request: &TrainingRequest,
) -> Result<ExecutionPlan> {
    recipe.validate_against_source_package(source_package)?;
    if !target_training_request.parameter_patches.is_empty()
        || !target_training_request.patch_policies.is_empty()
    {
        return contract_error(
            "portable full refit target request must not carry parameter patches".to_string(),
        );
    }
    let target_projection = target_training_request.project()?;
    let target_plan = target_projection.plan;
    let source_plan = &source_package.effective_plan;

    if source_plan.graph_plan.graph != target_plan.graph_plan.graph
        || source_plan.controller_manifests != target_plan.controller_manifests
    {
        return contract_error(
            "portable full refit target request does not match the parent graph/controller topology"
                .to_string(),
        );
    }
    validate_portable_refit_node_shape(source_plan, &target_plan)?;
    validate_portable_refit_binding_shape(source_plan, &target_plan)?;

    let mut derived = source_plan.clone();
    derived.campaign.data_bindings = target_plan.campaign.data_bindings.clone();
    derived.fold_set = target_plan.fold_set.clone();
    match (
        derived.campaign.split_invocation.as_mut(),
        target_plan.campaign.split_invocation.as_ref(),
    ) {
        (Some(source_split), Some(target_split)) => {
            source_split.fold_set = target_split.fold_set.clone();
        }
        (None, None) => {}
        _ => {
            return contract_error(
                "portable full refit target request changes whether the parent has a fold universe"
                    .to_string(),
            );
        }
    }
    for (node_id, node) in &mut derived.node_plans {
        node.data_bindings = target_plan
            .node_plans
            .get(node_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "portable full refit target plan is missing parent node `{node_id}`"
                ))
            })?
            .data_bindings
            .clone();
    }
    derived.campaign_fingerprint = stable_json_fingerprint(&derived.campaign)?;
    derived.validate()?;
    validate_portable_refit_target_plan(recipe, &derived)?;
    Ok(derived)
}

/// Validate a persisted V3 target plan against the parent recipe without
/// reusing the parent's cohort-specific plan fingerprint.
pub fn validate_portable_refit_target_plan(
    recipe: &PortableRefitRecipe,
    plan: &ExecutionPlan,
) -> Result<()> {
    recipe.validate()?;
    plan.validate()?;
    crate::runtime::refuse_fold_models(plan)?;
    let selected_variant = plan
        .variants
        .iter()
        .find(|variant| variant.variant_id == recipe.selected_variant_id)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "portable full refit selected variant is absent from target plan".to_string(),
            )
        })?;
    let selected_parameters = plan
        .node_plans
        .iter()
        .map(|(node_id, node)| (node_id.clone(), node.params.clone()))
        .collect::<BTreeMap<_, _>>();
    if selected_variant.fingerprint != recipe.selected_variant_fingerprint
        || tcv1_fingerprint(
            &(selected_variant.fingerprint.clone(), selected_parameters),
            "portable refit selected parameter projection",
        )? != recipe.selected_parameter_projection_fingerprint
    {
        return contract_error(
            "portable full refit target selected parameters do not match the parent recipe"
                .to_string(),
        );
    }
    for controller in &recipe.controllers {
        let node = plan.node_plans.get(&controller.node_id).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "portable full refit recipe controller node `{}` is absent from target plan",
                controller.node_id
            ))
        })?;
        let manifest = plan
            .controller_manifests
            .get(&node.controller_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "portable full refit target node `{}` has no controller manifest",
                    node.node_id
                ))
            })?;
        if node.controller_id != controller.controller_id
            || node.controller_version != controller.controller_version
            || node.controller_capabilities != controller.capabilities
            || tcv1_fingerprint(manifest, "portable refit controller manifest")?
                != controller.manifest_fingerprint
        {
            return contract_error(format!(
                "portable full refit target controller `{}` does not match the parent recipe",
                controller.node_id
            ));
        }
    }
    Ok(())
}

fn validate_portable_refit_node_shape(
    source: &ExecutionPlan,
    target: &ExecutionPlan,
) -> Result<()> {
    if source.node_plans.keys().collect::<BTreeSet<_>>()
        != target.node_plans.keys().collect::<BTreeSet<_>>()
    {
        return contract_error(
            "portable full refit target request node set differs from the parent".to_string(),
        );
    }
    for node_id in source.node_plans.keys() {
        let mut parent = source.node_plans[node_id].clone();
        let mut candidate = target.node_plans[node_id].clone();
        // Parent parameter values are the selected model.  The new cohort's
        // request is not allowed to override them, so they are intentionally
        // excluded from the target-request shape comparison.
        parent.params.clear();
        candidate.params.clear();
        parent.params_fingerprint = stable_json_fingerprint(&parent.params)?;
        candidate.params_fingerprint = stable_json_fingerprint(&candidate.params)?;
        parent.data_bindings.clear();
        candidate.data_bindings.clear();
        if parent != candidate {
            return contract_error(format!(
                "portable full refit target node `{node_id}` changes parent execution shape"
            ));
        }
    }
    Ok(())
}

fn validate_portable_refit_binding_shape(
    source: &ExecutionPlan,
    target: &ExecutionPlan,
) -> Result<()> {
    let source_bindings = portable_refit_binding_map(source)?;
    let target_bindings = portable_refit_binding_map(target)?;
    if source_bindings.keys().collect::<BTreeSet<_>>()
        != target_bindings.keys().collect::<BTreeSet<_>>()
    {
        return contract_error(
            "portable full refit target request data-binding coordinates differ from the parent"
                .to_string(),
        );
    }
    for (key, parent) in source_bindings {
        let candidate = &target_bindings[&key];
        let mut parent = parent.clone();
        let mut candidate = candidate.clone();
        // Cohort identity is deliberately re-attested by the target request,
        // data identities and influence manifest.  All actual execution/data
        // view semantics remain exact below.
        parent.request_id = "portable_refit:target_cohort".to_string();
        candidate.request_id = parent.request_id.clone();
        parent.schema_fingerprint = "0".repeat(64);
        candidate.schema_fingerprint = parent.schema_fingerprint.clone();
        parent.relation_fingerprint = parent.relation_fingerprint.as_ref().map(|_| "0".repeat(64));
        candidate.relation_fingerprint = candidate
            .relation_fingerprint
            .as_ref()
            .map(|_| "0".repeat(64));
        if parent != candidate {
            return contract_error(format!(
                "portable full refit target binding `{key}` changes parent data-view semantics"
            ));
        }
    }
    Ok(())
}

fn portable_refit_binding_map(
    plan: &ExecutionPlan,
) -> Result<BTreeMap<String, crate::data::DataBinding>> {
    let mut bindings = BTreeMap::new();
    for binding in plan.campaign.data_bindings.values().flatten() {
        let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        if bindings.insert(key.clone(), binding.clone()).is_some() {
            return contract_error(format!(
                "portable full refit plan has duplicate data-binding key `{key}`"
            ));
        }
    }
    Ok(bindings)
}

/// Execute exactly one portable native full refit from a closed recipe.
///
/// The function has no V2 replay input. A declared nested-stacking target
/// first rebuilds its own selected-variant inner/outer OOF evidence, then runs
/// the ordinary `REFIT` phase. This is target-cohort execution only: it never
/// resumes source CV, selection, scores, caches, or artifacts. Non-stacking
/// plans retain the direct REFIT path. All source/recipe/cohort checks occur
/// before the data provider is queried. It intentionally returns execution
/// evidence rather than synthesising a TrainingOutcome: V3 persistence must
/// add the new outcome/bundle/package atomically in its owning writer.
pub fn execute_portable_full_refit(
    input: PortableFullRefitExecutionInput<'_>,
) -> Result<PortableFullRefitExecution> {
    input
        .recipe
        .validate_against_source_package(input.source_package)?;
    input.target_training_request.validate()?;
    if input.target_training_request.request_fingerprint
        != input.target_training_request_fingerprint
        || input.target_training_request.data_identities != input.target_data_identities
    {
        return contract_error(
            "portable full refit target request does not exactly bind provided cohort evidence"
                .to_string(),
        );
    }
    let provenance = PortableRefitProvenance::from_target_cohort(
        input.recipe,
        input.target_training_request_fingerprint,
        input.target_data_identities,
        input.target_training_influence,
    )?;
    let derived_target_plan = derive_portable_full_refit_target_plan(
        input.recipe,
        input.source_package,
        input.target_training_request,
    )?;
    if input.target_plan != &derived_target_plan {
        return contract_error(
            "portable full refit target plan is not the deterministic parent-plus-cohort derivation"
                .to_string(),
        );
    }
    let selected_variant = input
        .target_plan
        .variants
        .iter()
        .find(|variant| variant.variant_id == input.recipe.selected_variant_id)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "portable full refit selected variant is absent from target plan".to_string(),
            )
        })?;
    if selected_variant.fingerprint != input.recipe.selected_variant_fingerprint {
        return contract_error(
            "portable full refit target selected variant does not match parent recipe".to_string(),
        );
    }
    let mut ctx = RunContext::new(input.run_id.clone(), derived_target_plan.campaign.root_seed);
    ctx.resource_limits = Some(input.target_training_request.options.resources.clone());
    ctx.variant_id = Some(input.recipe.selected_variant_id.clone());
    if let Some(nested) = nested_stacking_campaign_plan(&derived_target_plan)? {
        // Ridge's full refit trains only from target-cohort OOF base features.
        // Recreate those scheduler-owned nested scopes for the already selected
        // variant; this is not a CV/SELECT replay of the parent package.
        SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                &derived_target_plan,
                input.controllers,
                input.data_provider,
                &mut ctx,
                Phase::FitCv,
            )
            .map_err(DagMlError::outside_cross_validation)?;
        // The following REFIT consumes only report-grade outer OOF rows. Check
        // their presence at the phase boundary so a nested target cannot fall
        // through to a less actionable generic OOF failure while rebuilding a
        // stack on a fresh cohort.
        let expected_outer_folds = nested
            .outer_scopes
            .iter()
            .map(|scope| scope.outer_fold_id.clone())
            .collect::<BTreeSet<_>>();
        for edge in derived_target_plan
            .graph_plan
            .graph
            .edges
            .iter()
            .filter(|edge| edge.target.node_id == nested.meta_node_id && edge.contract.requires_oof)
        {
            let observed_outer_folds = ctx
                .prediction_store
                .find(
                    Some(&edge.source.node_id),
                    Some(&PredictionPartition::Validation),
                    None,
                )
                .into_iter()
                .filter(|block| {
                    block
                        .fold_id
                        .as_ref()
                        .is_some_and(|fold_id| expected_outer_folds.contains(fold_id))
                })
                .map(|block| block.fold_id.clone().expect("filtered above"))
                .collect::<BTreeSet<_>>();
            if observed_outer_folds != expected_outer_folds {
                return Err(DagMlError::OofValidation(format!(
                    "portable full refit nested FIT_CV did not retain exact outer OOF folds for `{}.{}` -> `{}.{}`; expected {:?}, observed {:?}",
                    edge.source.node_id,
                    edge.source.port_name,
                    edge.target.node_id,
                    edge.target.port_name,
                    expected_outer_folds,
                    observed_outer_folds,
                )));
            }
        }
    }
    let mut artifact_store = InMemoryArtifactStore::new();
    let results = SequentialScheduler
        .execute_campaign_phase_with_data_provider_and_artifact_store(
            &derived_target_plan,
            input.controllers,
            input.data_provider,
            &mut artifact_store,
            &mut ctx,
            Phase::Refit,
        )?;
    let refit_artifacts = artifact_store.refit_artifacts();
    if refit_artifacts.is_empty() {
        return contract_error(
            "portable full refit produced no durable native artifact".to_string(),
        );
    }
    let mut raw_artifact_payloads = BTreeMap::new();
    for record in &refit_artifacts {
        record.validate()?;
        let controller = input
            .controllers
            .get(&record.controller_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                "portable full refit artifact `{}` has no registered controller `{}` for export",
                record.artifact.id, record.controller_id
            ))
            })?;
        let payload = controller
            .export_artifact_payload(&record.artifact.id)?
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "portable full refit controller `{}` did not export durable payload `{}`",
                    record.controller_id, record.artifact.id
                ))
            })?;
        if raw_artifact_payloads
            .insert(record.artifact.id.clone(), payload)
            .is_some()
        {
            return contract_error(
                "portable full refit produced duplicate durable artifact identifiers".to_string(),
            );
        }
    }
    Ok(PortableFullRefitExecution {
        run_id: input.run_id,
        provenance,
        effective_plan: derived_target_plan,
        results,
        refit_artifacts,
        raw_artifact_payloads,
    })
}
