impl TrainingOutcome {
    fn validate_ensemble_averages(&self, kinds: &crate::runtime::TrainingScoreKinds) -> Result<()> {
        let mut seen = BTreeSet::new();
        for average in &self.ensemble_averages {
            let predictions = &average.predictions;
            let targets = &average.y_true;
            let width = predictions.validate_shape()?;
            average.validate_classification_evidence()?;
            if targets.validate_shape()? != width
                || predictions.unit_ids != targets.unit_ids
                || predictions.level != targets.level
                || predictions.target_names != targets.target_names
            {
                return contract_error(
                    "training outcome CV ensemble predictions and targets must align exactly",
                );
            }
            if !matches!(
                predictions.partition,
                PredictionPartition::Train | PredictionPartition::Test
            ) || !matches!(
                predictions.fold_id.as_ref().map(FoldId::as_str),
                Some("avg" | "w_avg")
            ) {
                return contract_error(
                    "training outcome CV ensemble must identify train/test fold avg or w_avg",
                );
            }
            let key = (
                predictions.producer_node.clone(),
                predictions.producer_port.clone(),
                predictions.partition.clone(),
                predictions.fold_id.clone(),
                predictions.level,
            );
            if !seen.insert(key) {
                return contract_error("training outcome has duplicate CV ensemble blocks");
            }
            let matching_reports = self
                .score_set
                .reports
                .iter()
                .filter(|report| {
                    (report.variant_id.is_none()
                        || report.variant_id.as_ref() == Some(&self.selected_variant_id))
                        && report.producer_node == predictions.producer_node
                        && report.producer_port == predictions.producer_port
                        && report.partition == predictions.partition
                        && report.fold_id == predictions.fold_id
                        && report.level == predictions.level
                })
                .collect::<Vec<_>>();
            let [report] = matching_reports.as_slice() else {
                return contract_error(
                    "training outcome CV ensemble has no unique selected score report",
                );
            };
            if report.row_count != predictions.unit_ids.len()
                || report.target_width != width
                || report.target_names != predictions.target_names
            {
                return contract_error(
                    "training outcome CV ensemble shape differs from score report",
                );
            }
            let scoring = crate::runtime::ScoreMetrics::Typed(kinds);
            let binary = scoring.binary_targets(&predictions.producer_node);
            let metrics = if binary {
                scoring
                    .for_output(&predictions.producer_node, &predictions.producer_port)
                    .0
            } else {
                kinds.further.after(SCORE_METRICS)
            };
            let rescored = crate::metrics::score_aggregate_block(
                predictions,
                targets,
                &metrics,
                binary,
                average.classification_probabilities.as_ref(),
            )?;
            if !training_metric_maps_match(&rescored, report, kinds) {
                return contract_error(
                    "training outcome CV ensemble values disagree with score report",
                );
            }
        }
        Ok(())
    }

    fn validate_oof_averages(
        &self,
        kinds: &crate::runtime::TrainingScoreKinds,
        reports: &BTreeMap<crate::metrics::ScoreReportKey, &RegressionMetricReport>,
    ) -> Result<()> {
        self.validate_oof_average_blocks(&self.oof_averages, &self.selected_variant_id, kinds, reports)?;
        let ranked = self.execution_bundle.selections.values()
            .flat_map(|decision| &decision.ranked_candidates)
            .map(|candidate| candidate.candidate_id.as_str());
        let unranked = self.score_set.failed_variants.iter().map(|one| one.variant_id.as_str());
        let mut remaining = ranked.chain(unranked).collect::<BTreeSet<_>>();
        for variant in &self.variant_oof_averages {
            if variant.variant_id == self.selected_variant_id
                || variant.oof_averages.is_empty()
                || !remaining.remove(variant.variant_id.as_str())
            {
                return contract_error(
                    "training outcome variant OOF averages must identify a unique non-selected variant",
                );
            }
            self.validate_oof_average_blocks(&variant.oof_averages, &variant.variant_id, kinds, reports)?;
        }
        Ok(())
    }

    fn validation_score_kinds(&self, graph: &crate::graph::GraphSpec) -> Result<crate::runtime::TrainingScoreKinds> {
        let outputs = self
            .outputs
            .iter()
            .map(|output| {
                let binding = &output.binding;
                ResolvedTrainingOutput {
                    output_id: binding.binding_id.clone(),
                    node_id: binding.node_id.clone(),
                    port_name: binding.port_name.clone(),
                    prediction_level: binding.prediction_level,
                    unit_level: binding.unit_level,
                    prediction_kind: binding.prediction_kind,
                    target_names: binding.target_names.clone(),
                    target_units: binding.target_units.clone(),
                    class_labels: binding.class_labels.clone(),
                    output_order: binding.output_order,
                    target_space: binding.target_space.clone(),
                }
            })
            .collect::<Vec<_>>();
        let selected = self.score_set.selection_metric.as_deref();
        let mut kinds = crate::runtime::training_score_kinds(graph, &outputs);
        if let Some(metric) = selected.and_then(RegressionMetricKind::from_name) {
            kinds = kinds.selecting(&metric.into());
        }
        kinds.bind_classification_report(graph)?;
        // A stacked classifier's base models are absent from the public output
        // bindings. Recover their metric family from the same signed operator or
        // decision evidence used at execution, never from the reported scores.
        for node in &graph.nodes {
            if let Some(operator) = &node.operator {
                if crate::class_vocabulary::operator_classification(operator)?.is_some() {
                    crate::runtime::bind_class_score_kind(
                        &mut kinds,
                        &node.id,
                        &Some("y_hat".into()),
                    )?;
                }
            }
        }
        for average in self
            .oof_averages
            .iter()
            .chain(&self.ensemble_averages)
            .chain(
                self.variant_oof_averages
                    .iter()
                    .flat_map(|variant| &variant.oof_averages),
            )
        {
            if let Some(evidence) = &average.classification_probabilities {
                if evidence.point_is_class_label {
                    crate::runtime::bind_class_score_kind(
                        &mut kinds,
                        &evidence.producer_node,
                        &evidence.producer_port,
                    )?;
                }
            }
        }
        Ok(kinds)
    }

    fn validate_oof_average_blocks(
        &self,
        averages: &[OofAverageBlock],
        variant_id: &VariantId,
        kinds: &crate::runtime::TrainingScoreKinds,
        reports: &BTreeMap<crate::metrics::ScoreReportKey, &RegressionMetricReport>,
    ) -> Result<()> {
        let mut seen = BTreeSet::new();
        for average in averages {
            let predictions = &average.predictions;
            let targets = &average.y_true;
            let width = predictions.validate_shape()?;
            average.validate_classification_evidence()?;
            if targets.validate_shape()? != width
                || predictions.unit_ids != targets.unit_ids
                || predictions.level != targets.level
                || predictions.target_names != targets.target_names
            {
                return contract_error(
                    "training outcome OOF average predictions and targets must align exactly",
                );
            }
            if predictions.partition != PredictionPartition::Validation
                || !matches!(
                    predictions.fold_id.as_ref().map(FoldId::as_str),
                    Some("avg" | "w_avg")
                )
            {
                return contract_error(
                    "training outcome OOF average must identify validation fold avg or w_avg",
                );
            }
            let key = (
                &predictions.producer_node,
                &predictions.producer_port,
                &predictions.fold_id,
                predictions.level,
            );
            if !seen.insert(key) {
                return contract_error("training outcome has duplicate OOF average blocks");
            }
            let key = crate::metrics::ScoreReportKey {
                producer_node: predictions.producer_node.clone(),
                producer_port: predictions.producer_port.clone(),
                variant_id: Some(variant_id.clone()),
                partition: predictions.partition.clone(),
                fold_id: predictions.fold_id.clone(),
                level: predictions.level,
            };
            let Some(report) = reports.get(&key) else {
                return contract_error(
                    "training outcome OOF average has no unique selected-variant score report",
                );
            };
            if report.row_count != predictions.unit_ids.len()
                || report.target_width != width
                || report.target_names != predictions.target_names
            {
                return contract_error(
                    "training outcome OOF average shape differs from selected score report",
                );
            }
            let scoring = crate::runtime::ScoreMetrics::Typed(kinds);
            let binary = scoring.binary_targets(&predictions.producer_node);
            let metrics = if binary {
                scoring
                    .for_output(&predictions.producer_node, &predictions.producer_port)
                    .0
            } else {
                kinds.further.after(SCORE_METRICS)
            };
            let rescored = crate::metrics::score_aggregate_block(
                predictions,
                targets,
                &metrics,
                binary,
                average.classification_probabilities.as_ref(),
            )?;
            if !training_metric_maps_match(&rescored, report, kinds) {
                return contract_error(
                    "training outcome OOF average values disagree with selected score report",
                );
            }
        }
        Ok(())
    }

    /// Strictly parse a self-fingerprinted W0 outcome without losing the JSON
    /// integer-versus-binary64 token distinction before verification.
    pub fn from_json(json: &str) -> Result<Self> {
        Self::from_json_beside(json, &StatesBeside::new())
    }

    /// [`Self::from_json`] of a text whose fitted states stand beside it.
    pub fn from_json_beside(json: &str, states: &StatesBeside) -> Result<Self> {
        let typed = parse_typed_json(json).map_err(|error| {
            DagMlError::CampaignValidation(format!(
                "training outcome is not strict TCV1 JSON: {error}"
            ))
        })?;
        Self::read_signed(typed, || serde_json::from_str(json), states)
    }

    /// The same contract in a structured record whose JSON has already been decoded.
    pub fn from_value_beside(value: &serde_json::Value, states: &StatesBeside) -> Result<Self> {
        Self::read_signed(
            crate::canonical::typed_serde_value(value),
            // Preserve the line and column of a refusal in the record's JSON.
            || {
                Self::deserialize(value)
                    .or_else(|_| serde_json::from_slice(&serde_json::to_vec(value)?))
            },
            states,
        )
    }

    pub(crate) fn read_signed(
        typed: crate::canonical::TypedCanonicalValue,
        read: impl FnOnce() -> serde_json::Result<Self>,
        states: &StatesBeside,
    ) -> Result<Self> {
        typed.require_version("training outcome", TRAINING_OUTCOME_SCHEMA_VERSION)?;
        let signed = signed_form(typed, &["execution_bundle"]);
        let raw_fingerprint = training_outcome_fingerprint(signed).map_err(|error| {
            DagMlError::CampaignValidation(format!(
                "training outcome fingerprint preimage is invalid: {error}"
            ))
        })?;
        let mut outcome: Self = read()?;
        outcome.execution_bundle.attach_states(states);
        if outcome.outcome_fingerprint != raw_fingerprint {
            return contract_error(
                "training outcome fingerprint does not match original TCV1 JSON",
            );
        }
        outcome.validate()?;
        Ok(outcome)
    }

    pub fn compute_fingerprint(&self) -> Result<String> {
        let left_out = [&["outcome_fingerprint"], UNSIGNED_OUTCOME_FIELDS].concat();
        portable_signature(self, &left_out, "training outcome")
    }

    /// The outcome with the signature of its content, once it is checked.
    pub(crate) fn signed(mut self) -> Result<Self> {
        self.validate_structure()?;
        self.sign()?;
        Ok(self)
    }

    /// Write the signature of the content, which nobody changes after that.
    pub fn sign(&mut self) -> Result<()> {
        self.outcome_fingerprint = self.compute_fingerprint()?;
        Ok(())
    }

    /// The package of an outcome that nobody has signed yet. It names the signature that
    /// [`Self::sign`] would write.
    pub fn signed_package(
        &self,
        package_id: impl Into<String>,
        fitted_artifact_mode: FittedArtifactMode,
        artifact_load_mode: ArtifactLoadMode,
    ) -> Result<PortablePredictorPackage> {
        let mut reference = self.validated_reference()?;
        reference.outcome_fingerprint = self.compute_fingerprint()?;
        let id = package_id.into();
        self.package(id, reference, fitted_artifact_mode, artifact_load_mode)
    }

    pub fn data_identities_fingerprint(&self) -> Result<String> {
        signature(&self.data_identities, &[], "training outcome data identities")
    }

    pub fn execution_bundle_fingerprint(&self) -> Result<String> {
        signature(&self.execution_bundle, &[], "training outcome execution bundle")
    }

    fn pre_conformal_outcome(&self) -> Result<Self> {
        let mut source = self.clone();
        source.conformal_calibration = None;
        source.conformal_calibration_replay = None;
        source.execution_bundle.conformal_calibration = None;
        source.signed()
    }

    fn pre_conformal_outcome_fingerprint(&self) -> Result<String> {
        Ok(self.pre_conformal_outcome()?.outcome_fingerprint)
    }

    /// Attach native split-conformal state after an ordinary identity-attested
    /// calibration replay.  The bundle retains a typed reference and the
    /// outcome owns the complete signed quantiles.
    pub(crate) fn attach_conformal_calibration(
        &mut self,
        calibration: ConformalCalibration,
        replay: TrainingReplayOutcome,
    ) -> Result<()> {
        self.validate()?;
        calibration.validate()?;
        let request = replay_request_from_outcome(&replay);
        replay.validate_against(self, &request)?;
        let binding = self
            .outputs
            .iter()
            .find(|output| output.binding.binding_id == calibration.binding_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "conformal calibration binding is absent from training outcome".to_string(),
                )
            })?;
        if binding.binding.target_names != calibration.target_names {
            return Err(DagMlError::RuntimeValidation(
                "conformal calibration target order does not match training outcome binding"
                    .to_string(),
            ));
        }
        let fold_set = self.effective_plan.fold_set.as_ref().ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "conformal calibration requires a source FoldSet".to_string(),
            )
        })?;
        let context = &calibration.context;
        if context.predictor_binding_fingerprint != binding.binding.binding_fingerprint
            || context.source_training_outcome_fingerprint != self.outcome_fingerprint
            || context.data_identities_fingerprint != self.data_identities_fingerprint()?
            || context.fold_set_fingerprint != fold_set_fingerprint(fold_set)?
            || context.training_influence_fingerprint
                != self.training_influence.manifest_fingerprint
        {
            return Err(DagMlError::RuntimeValidation(
                "conformal calibration context does not exactly match its training outcome"
                    .to_string(),
            ));
        }
        let training_ids = self
            .training_influence
            .entries
            .iter()
            .flat_map(|entry| {
                entry
                    .physical_sample_ids
                    .iter()
                    .chain(entry.origin_sample_ids.iter())
            })
            .collect::<BTreeSet<_>>();
        if context
            .calibration_cohort
            .physical_sample_ids
            .iter()
            .chain(context.calibration_cohort.origin_sample_ids.iter())
            .any(|id| training_ids.contains(id))
        {
            return Err(DagMlError::RuntimeValidation(
                "conformal calibration cohort overlaps training influence closure".to_string(),
            ));
        }
        self.execution_bundle.conformal_calibration = Some(calibration.reference()?);
        self.conformal_calibration = Some(calibration);
        self.conformal_calibration_replay = Some(replay);
        *self = self.clone().signed()?;
        Ok(())
    }

    /// Build the compact cross-link embedded by a portable predictor package.
    pub fn to_reference(&self) -> Result<TrainingOutcomeRef> {
        self.validate()?;
        self.validated_reference()
    }

    /// The cross-link of an outcome that has just passed validation.
    pub fn validated_reference(&self) -> Result<TrainingOutcomeRef> {
        validate_sha256(
            "training outcome request",
            &self.training_request_fingerprint,
        )?;
        Ok(TrainingOutcomeRef {
            outcome_id: self.outcome_id.clone(),
            outcome_fingerprint: self.outcome_fingerprint.clone(),
            pre_conformal_outcome_fingerprint: self
                .conformal_calibration
                .as_ref()
                .map(|_| self.pre_conformal_outcome_fingerprint())
                .transpose()?,
            training_request_fingerprint: self.training_request_fingerprint.clone(),
            effective_plan_fingerprint: self.effective_plan_fingerprint.clone(),
            execution_bundle_id: self.execution_bundle.bundle_id.clone(),
            execution_bundle_fingerprint: self.execution_bundle_fingerprint()?,
            data_identities_fingerprint: self.data_identities_fingerprint()?,
            output_binding_fingerprints: self
                .outputs
                .iter()
                .map(|output| output.binding.binding_fingerprint.clone())
                .collect(),
            training_influence_fingerprint: self.training_influence.manifest_fingerprint.clone(),
        })
    }

    /// Export a self-contained portable predictor package contract from this
    /// training outcome. Runtime handles are never serialized; host-sidecar
    /// artifacts are represented only by their signed artifact descriptors and
    /// must be resolved into process-local handles by `PortablePredictorPackage::load_with`.
    pub fn to_portable_predictor_package(
        &self,
        package_id: impl Into<String>,
        fitted_artifact_mode: FittedArtifactMode,
        artifact_load_mode: ArtifactLoadMode,
    ) -> Result<PortablePredictorPackage> {
        self.verify_signature()?;
        let (id, reference) = (package_id.into(), self.validated_reference()?);
        self.package(id, reference, fitted_artifact_mode, artifact_load_mode)
    }

    fn package(
        &self,
        package_id: String,
        training_outcome: TrainingOutcomeRef,
        fitted_artifact_mode: FittedArtifactMode,
        artifact_load_mode: ArtifactLoadMode,
    ) -> Result<PortablePredictorPackage> {
        let template = PredictorTemplate::of_plan(&self.effective_plan)?;
        let output_bindings = self
            .outputs
            .iter()
            .map(|output| output.binding.clone())
            .collect::<Vec<_>>();
        let predictor_node_ids = predictor_closure(
            &self.effective_plan,
            output_bindings
                .iter()
                .map(|binding| binding.node_id.clone()),
        )?
        .into_iter()
        .collect::<Vec<_>>();
        let mut artifact_bindings = self
            .execution_bundle
            .refit_artifacts
            .iter()
            .map(|record| PackageArtifactBinding {
                artifact_id: record.artifact.id.clone(),
                load_mode: artifact_load_mode,
            })
            .collect::<Vec<_>>();
        artifact_bindings.sort_by(|left, right| left.artifact_id.cmp(&right.artifact_id));
        let mut package = PortablePredictorPackage {
            schema_version: PORTABLE_PREDICTOR_PACKAGE_SCHEMA_VERSION,
            package_id,
            template,
            training_request_fingerprint: self.training_request_fingerprint.clone(),
            training_outcome,
            effective_plan: self.effective_plan.clone(),
            execution_bundle: self.execution_bundle.clone(),
            conformal_calibration: self.conformal_calibration.clone(),
            conformal_calibration_replay: self.conformal_calibration_replay.clone(),
            output_bindings,
            run_output_bindings: Vec::new(),
            predictor_node_ids,
            training_influence: Some(self.training_influence.clone()),
            data_identities: self.data_identities.clone(),
            fitted_artifact_mode,
            artifact_bindings,
            package_fingerprint: zero_fingerprint(),
        };
        package.package_fingerprint = package.compute_fingerprint()?;
        package.validate_content(Some(&self.training_influence))?;
        Ok(package)
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_structure()?;
        self.validate_stored_averages()?;
        self.verify_signature()
    }

    /// The content is still the one that was checked and signed.
    fn verify_signature(&self) -> Result<()> {
        if self.outcome_fingerprint != self.compute_fingerprint()? {
            return contract_error("training outcome fingerprint does not match TCV1 content");
        }
        Ok(())
    }

    /// Score the stored averages again. The run that made them has just done it.
    fn validate_stored_averages(&self) -> Result<()> {
        let union = crate::training::training_operator_union_plan(&self.effective_plan)?;
        let plan = union.as_ref().map_or(&self.effective_plan, |(plan, _)| plan);
        let score_kinds = self.validation_score_kinds(&plan.graph_plan.graph)?;
        let reports = self.score_set.validated_reports()?;
        self.validate_oof_averages(&score_kinds, &reports)?;
        self.validate_cv_scores(&reports)?;
        self.validate_ensemble_averages(&score_kinds)
    }

    /// Compute again, from the scores of the folds, the scores of folds that hold rows out several
    /// times. The averages of an outcome have one prediction for each row, and not each of them.
    fn validate_cv_scores(
        &self,
        reports: &BTreeMap<crate::metrics::ScoreReportKey, &RegressionMetricReport>,
    ) -> Result<()> {
        let Some(folds) = self.effective_plan.fold_set.as_deref() else {
            return Ok(());
        };
        let mut averages = BTreeMap::from([(&self.selected_variant_id, &self.oof_averages)]);
        for other in &self.variant_oof_averages {
            averages.insert(&other.variant_id, &other.oof_averages);
        }
        for (key, report) in reports {
            if key.partition != PredictionPartition::Validation
                || key.fold_id.as_ref().map(FoldId::as_str) != Some(crate::runtime::CV_SCORE)
            {
                continue;
            }
            let own = key.variant_id.as_ref().and_then(|id| averages.get(id));
            let own = own.into_iter().copied().flatten().filter(|average| {
                average.predictions.producer_node == key.producer_node
                    && average.predictions.producer_port == key.producer_port
            });
            let own = own.map(|average| average.y_true.has_missing_values());
            // The report of a fold does not say how many of its rows have a measured value: the
            // measured values of the averages say that none is missing.
            let measured = own.reduce(|one, other| one || other) == Some(false);
            if measured && !crate::runtime::follows_from_folds(report, folds, reports) {
                return contract_error(
                    "training outcome cross-validation score disagrees with the scores of its folds",
                );
            }
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<()> {
        if self.schema_version != TRAINING_OUTCOME_SCHEMA_VERSION {
            return contract_error(format!(
                "training outcome uses unsupported schema_version {}, expected {}",
                self.schema_version, TRAINING_OUTCOME_SCHEMA_VERSION
            ));
        }
        crate::campaign::refuse_retired_wire_keys(
            &self.diagnostics,
            "training outcome diagnostics",
        )?;
        RunId::new(self.outcome_id.clone()).map_err(|error| {
            DagMlError::CampaignValidation(format!(
                "training outcome_id is not a portable identifier: {error}"
            ))
        })?;
        validate_sha256(
            "training outcome request",
            &self.training_request_fingerprint,
        )?;
        validate_sha256("training outcome plan", &self.effective_plan_fingerprint)?;
        validate_sha256(
            "training outcome selected variant",
            &self.selected_variant_fingerprint,
        )?;
        validate_sha256("training outcome", &self.outcome_fingerprint)?;
        self.effective_plan.validate()?;
        crate::class_vocabulary::validate_class_vocabulary_plan(&self.effective_plan)?;
        if self.effective_plan_fingerprint
            != signature(&self.effective_plan, &[], "training outcome effective plan")?
        {
            return contract_error(
                "training outcome effective_plan_fingerprint does not match TCV1 plan content",
            );
        }

        let selected = self
            .effective_plan
            .variants
            .iter()
            .filter(|variant| variant.variant_id == self.selected_variant_id)
            .collect::<Vec<_>>();
        let [selected] = selected.as_slice() else {
            return contract_error(
                "training outcome selected_variant_id is absent or duplicated in effective plan",
            );
        };
        if selected.fingerprint != self.selected_variant_fingerprint {
            return contract_error(
                "training outcome selected_variant_fingerprint does not match effective plan",
            );
        }
        let expected_patches = selected_variant_parameter_patches(selected)?;
        validate_outcome_parameter_patches(
            &self.effective_plan,
            &self.parameter_patches,
            &expected_patches,
        )?;
        if self
            .parameter_patches
            .iter()
            .any(|patch| patch.namespace == ParameterNamespace::Operator)
            && !self
                .training_influence
                .entries
                .iter()
                .any(|entry| entry.kind == TrainingInfluenceKind::HpoSelection)
        {
            return contract_error(
                "training outcome parameter patches require hpo_selection influence",
            );
        }

        self.validate_refit()?;
        self.score_set.validated_reports()?;
        crate::target_domain::validate_domain_outcome(self)?;
        let union = crate::training::training_operator_union_plan(&self.effective_plan)?;
        let scoring_plan = union.as_ref().map_or(&self.effective_plan, |(plan, _)| plan);
        let score_kinds = self.validation_score_kinds(&scoring_plan.graph_plan.graph)?;
        if self.score_set.plan_id != self.effective_plan.id {
            return contract_error("training outcome score_set.plan_id does not match plan");
        }
        if !self
            .score_set
            .reports
            .iter()
            .any(|report| report.variant_id.as_ref() == Some(&self.selected_variant_id))
        {
            return contract_error("training outcome score_set has no report for selected variant");
        }
        self.validate_selection_decision(union.as_ref(), &score_kinds)?;

        let closure = self.validate_outputs()?;
        let expected_predictor_execution_closure = self
            .effective_plan
            .node_plans
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>();
        if closure != expected_predictor_execution_closure {
            return contract_error(
                "training outcome predictor closure does not equal the explicit V1 predictor execution closure",
            );
        }
        self.training_influence.validate()?;
        if let Some((union, _)) = union {
            // SELECT genuinely fitted every union candidate; its signed influence
            // evidence includes those losers, whereas deployment artifacts do not.
            let selection_closure = union.node_plans.keys().cloned().collect();
            validate_influence_against_closure(
                &self.training_influence,
                &union,
                &selection_closure,
            )?;
        } else {
            validate_influence_against_closure(
                &self.training_influence,
                &self.effective_plan,
                &closure,
            )?;
        }
        let base_fit_nodes = self
            .training_influence
            .entries
            .iter()
            .filter(|entry| {
                matches!(
                    entry.kind,
                    TrainingInfluenceKind::TransformFit
                        | TrainingInfluenceKind::ModelFit
                        | TrainingInfluenceKind::TrainedMetaAggregation
                )
            })
            .filter_map(|entry| entry.node_id.clone())
            .collect::<BTreeSet<_>>();
        let graph = &self.effective_plan.graph_plan.graph;
        if self.outputs.iter().any(|output| {
            // A node that joins predictions fits nothing: the models that it reads do.
            let mut nodes = graph.nodes.iter();
            let node = nodes.find(|node| node.id == output.binding.node_id);
            let learners = node.map(|node| crate::training::terminal_learners(graph, node));
            let fitted = |id: &&str| base_fit_nodes.iter().any(|node| node.as_str() == *id);
            !learners.is_some_and(|ids| !ids.is_empty() && ids.iter().all(fitted))
        }) {
            return contract_error("training outcome output node has no fitting influence");
        }

        self.execution_bundle
            .validate_against_plan(&self.effective_plan)?;
        validate_oof_cache_namespaces(
            &self.effective_plan,
            &self.data_identities,
            &self.selected_variant_id,
            &self.execution_bundle,
        )?;
        if self.execution_bundle.selected_variant_id.as_ref() != Some(&self.selected_variant_id) {
            return contract_error(
                "training outcome execution bundle selected variant does not match outcome",
            );
        }
        if self.execution_bundle.scores.as_ref() != Some(&self.score_set) {
            return contract_error(
                "training outcome execution bundle scores do not equal score_set",
            );
        }
        if self.execution_bundle.native_hpo_resume_state != self.native_hpo_resume_state {
            return contract_error(
                "training outcome native HPO resume state does not equal execution bundle state",
            );
        }
        if self.execution_bundle.native_fold_hpo_state != self.native_fold_hpo_state {
            return contract_error("training outcome fold HPO state differs from execution bundle");
        }
        if let Some(state) = &self.native_fold_hpo_state {
            if !self.refit.requested {
                return contract_error("native fold HPO requires V2 completed REFIT outcome");
            }
            if state.provenance.data_identities_fingerprint
                != signature(&self.data_identities, &[], "fold HPO data identities")?
                || state.provenance.training_influence_fingerprint
                    != self.training_influence.manifest_fingerprint
                || state.provenance.relation_fingerprint
                    != self.training_influence.relation_fingerprint
            {
                return contract_error(
                    "native fold HPO root data/influence/relation provenance differs",
                );
            }
        }
        match (
            &self.conformal_calibration,
            &self.conformal_calibration_replay,
            &self.execution_bundle.conformal_calibration,
        ) {
            (Some(calibration), Some(replay), Some(reference)) => {
                if replay
                    .input_data_identities
                    .iter()
                    .any(|identity| identity.target_content_fingerprint.is_none())
                {
                    return contract_error("conformal calibration replay must bind target content");
                }
                reference.validate_against(calibration)?;
                let pre_conformal_source = self.pre_conformal_outcome()?;
                let replay_request = replay_request_from_outcome(replay);
                replay.validate_against(&pre_conformal_source, &replay_request)?;
                let binding = self
                    .outputs
                    .iter()
                    .find(|output| output.binding.binding_id == calibration.binding_id)
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "conformal calibration binding is absent from training outcome"
                                .to_string(),
                        )
                    })?;
                let fold_set = self.effective_plan.fold_set.as_ref().ok_or_else(|| {
                    DagMlError::RuntimeValidation(
                        "conformal calibration requires a source FoldSet".to_string(),
                    )
                })?;
                let context = &calibration.context;
                if binding.binding.target_names != calibration.target_names
                    || context.predictor_binding_fingerprint != binding.binding.binding_fingerprint
                    || context.source_training_outcome_fingerprint
                        != pre_conformal_source.outcome_fingerprint
                    || context.calibration_replay_outcome_fingerprint != replay.outcome_fingerprint
                    || context.data_identities_fingerprint != self.data_identities_fingerprint()?
                    || context.fold_set_fingerprint != fold_set_fingerprint(fold_set)?
                    || context.training_influence_fingerprint
                        != self.training_influence.manifest_fingerprint
                {
                    return contract_error(
                        "training outcome conformal context does not exactly cross-link its pre-calibration source",
                    );
                }
                if context.relation_fingerprint == self.training_influence.relation_fingerprint {
                    return contract_error(
                        "training outcome calibration relation authority must be distinct from development relations",
                    );
                }
                let replay_output = replay
                    .outputs
                    .iter()
                    .find(|output| output.binding.binding_id == calibration.binding_id)
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "conformal calibration replay is missing its selected binding"
                                .to_string(),
                        )
                    })?;
                let [point] = replay_output.predictions.as_slice() else {
                    return contract_error(
                        "conformal calibration replay requires exactly one selected point block",
                    );
                };
                if replay.phase != Phase::Predict
                    || replay_output.binding != binding.binding
                    || point.sample_ids != calibration.sample_ids
                    || point.sample_ids != context.calibration_cohort.physical_sample_ids
                    || replay.input_data_identities.iter().any(|identity| {
                        identity.relation_fingerprint != context.relation_fingerprint
                    })
                {
                    return contract_error(
                        "conformal calibration replay evidence does not match its selected binding, samples, or relation authority",
                    );
                }
                let training_ids = self
                    .training_influence
                    .entries
                    .iter()
                    .flat_map(|entry| {
                        entry
                            .physical_sample_ids
                            .iter()
                            .chain(entry.origin_sample_ids.iter())
                    })
                    .collect::<BTreeSet<_>>();
                if context
                    .calibration_cohort
                    .physical_sample_ids
                    .iter()
                    .chain(context.calibration_cohort.origin_sample_ids.iter())
                    .any(|id| training_ids.contains(id))
                {
                    return contract_error(
                        "conformal calibration cohort overlaps training influence closure",
                    );
                }
            }
            (None, None, None) => {}
            _ => {
                return contract_error(
                    "training outcome and execution bundle conformal state disagree",
                )
            }
        }
        if let Some(state) = &self.native_hpo_resume_state {
            let terminal_reports = state
                .completed_reports
                .iter()
                .map(|completed| completed.report.clone())
                .collect::<Vec<_>>();
            if self.score_set.reports != terminal_reports {
                return contract_error(
                    "training outcome score_set does not exactly retain native HPO terminal OOF reports",
                );
            }
        }
        self.validate_data_identities()?;
        validate_all_identity_relations(
            &self.data_identities,
            &self.training_influence.relation_fingerprint,
        )?;
        self.validate_artifacts(&closure)?;
        self.validate_lineage(&closure)?;
        match &self.portable_prediction_caches {
            Some(caches) => caches.validate_against_bundle(&self.execution_bundle)?,
            None if !self.execution_bundle.prediction_caches.is_empty() => {
                return contract_error(
                    "training outcome portable caches are null while bundle announces caches",
                );
            }
            None => {}
        }

        let expected_replay = derive_replayable_phases(
            &self.effective_plan,
            &closure,
            &self.refit,
            &self.execution_bundle,
            self.portable_prediction_caches.as_ref(),
        )?;
        if self.replayable_phases != expected_replay {
            return contract_error(
                "training outcome replayable_phases do not match the phases derivable from the full predictor closure and retained state",
            );
        }
        validate_sorted_unique_text("training outcome warnings", &self.warnings)?;
        Ok(())
    }

    fn validate_data_identities(&self) -> Result<()> {
        if self.data_identities.is_empty() {
            return contract_error("training outcome requires data identities");
        }
        let mut previous: Option<&str> = None;
        for identity in &self.data_identities {
            identity.validate()?;
            if previous.is_some_and(|key| key >= identity.requirement_key.as_str()) {
                return contract_error(
                    "training outcome data identities must be sorted and unique",
                );
            }
            previous = Some(identity.requirement_key.as_str());
            let requirement = self
                .execution_bundle
                .data_requirements
                .iter()
                .find(|requirement| requirement.key() == identity.requirement_key)
                .ok_or_else(|| {
                    DagMlError::CampaignValidation(format!(
                        "training outcome data identity `{}` has no bundle requirement",
                        identity.requirement_key
                    ))
                })?;
            if requirement.schema_fingerprint != identity.schema_fingerprint
                || requirement.plan_fingerprint != identity.plan_fingerprint
                || requirement.relation_fingerprint.as_ref() != Some(&identity.relation_fingerprint)
            {
                return contract_error(
                    "training outcome data identity does not match execution bundle requirement",
                );
            }
        }
        if self.data_identities.len() != self.execution_bundle.data_requirements.len() {
            return contract_error(
                "training outcome data identities do not exactly cover bundle data requirements",
            );
        }
        Ok(())
    }

    fn validate_selection_decision(
        &self,
        operator_union: Option<&crate::training::OperatorUnion>,
        kinds: &crate::runtime::TrainingScoreKinds,
    ) -> Result<()> {
        if self.selection_output_id.trim().is_empty() {
            return contract_error("training outcome selection_output_id is empty");
        }
        let bindings = self
            .outputs
            .iter()
            .filter(|output| output.binding.binding_id == self.selection_output_id)
            .collect::<Vec<_>>();
        let [selected_output] = bindings.as_slice() else {
            return contract_error(
                "training outcome selection_output_id does not resolve exactly one output",
            );
        };
        if self.execution_bundle.selections.len() != 1 {
            return contract_error(
                "training outcome execution bundle must contain exactly one SELECT decision",
            );
        }
        let (selection_key, decision) = self
            .execution_bundle
            .selections
            .iter()
            .next()
            .expect("selection length was checked");
        if selection_key != &decision.policy_id
            || decision.selected_candidate_id != self.selected_variant_id.as_str()
            || decision.metric_level
                != Some(
                    self.effective_plan
                        .campaign
                        .aggregation_policy
                        .selection_metric_level,
                )
            || decision.evaluation_scope != Some(EvaluationScope::Oof)
            || self.score_set.selection_metric.as_deref() != Some(decision.metric_name.as_str())
        {
            return contract_error(
                "training outcome SELECT decision metadata is inconsistent with selected output",
            );
        }
        let ranking = SelectionMetric {
            name: decision.metric_name.clone(),
            objective: decision.objective,
        };
        ranking.admit(selected_output.binding.prediction_kind)?;
        let mut source_producers = BTreeMap::new();
        if let Some((union, models)) = operator_union {
            let order = union
                .graph_plan
                .graph
                .metadata
                .get("by_source_source_order")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| {
                    DagMlError::CampaignValidation("operator source order is absent".into())
                })?;
            let mut output_indices = BTreeSet::new();
            for output in &self.outputs {
                let index = self
                    .effective_plan
                    .graph_plan
                    .graph
                    .nodes
                    .iter()
                    .find(|node| node.id == output.binding.node_id)
                    .and_then(|node| node.metadata.get("source_index"))
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| {
                        DagMlError::CampaignValidation("operator output has no source index".into())
                    })?;
                if output.binding.binding_id != format!("output:source_{index}")
                    || index as usize >= order.len()
                    || !output_indices.insert(index)
                    || source_output_node(&self.effective_plan, index)?.id != output.binding.node_id
                {
                    return contract_error(
                        "operator output binding differs from its signed source producer",
                    );
                }
            }
            if output_indices.len() != order.len() {
                return contract_error(
                    "operator outcome does not cover every signed source output",
                );
            }
            let source_index = self
                .effective_plan
                .graph_plan
                .graph
                .nodes
                .iter()
                .find(|node| node.id == selected_output.binding.node_id)
                .and_then(|node| node.metadata.get("source_index"))
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    DagMlError::CampaignValidation(
                        "selected output has no signed source index".into(),
                    )
                })?;
            let pruning = crate::plan::Pruning::operators(union, models).for_cv();
            for variant in &union.variants {
                let candidate = pruning.candidate(models, variant)?;
                let node = source_output_node(&candidate, source_index)?;
                let port = crate::training::terminal_port(node, &selected_output.binding.port_name);
                source_producers.insert(
                    variant.variant_id.clone(),
                    (node.id.clone(), port.to_string()),
                );
            }
            let selected = union
                .variants
                .iter()
                .find(|variant| variant.variant_id == self.selected_variant_id)
                .ok_or_else(|| {
                    DagMlError::CampaignValidation("selected operator variant is absent".into())
                })?;
            let pruned = crate::plan::Pruning::operators(union, models).candidate(models, selected)?;
            if pruned.graph_plan != self.effective_plan.graph_plan
                || union.variants != self.effective_plan.variants
            {
                return contract_error("operator effective graph or ranked inventory differs from signed native pruning");
            }
        }
        let scoring_plan = operator_union
            .map_or(&self.effective_plan, |(union, _)| union);
        let ranking_fold = crate::runtime::ranking_fold(&self.effective_plan);
        let mut reports_by_variant = BTreeMap::<VariantId, _>::new();
        for report in self.score_set.reports.iter().filter(|report| {
            let output = if source_producers.is_empty() {
                let binding = &selected_output.binding;
                Some((&binding.node_id, &binding.port_name))
            } else {
                let variant = report.variant_id.as_ref();
                let producer = variant.and_then(|id| source_producers.get(id));
                producer.map(|(node, port)| (node, port))
            };
            output.is_some_and(|(node, port)| {
                *node == report.producer_node
                    && producer_port_matches_graph_output(
                        scoring_plan,
                        node,
                        port,
                        &report.producer_port,
                    )
            }) && report.partition == PredictionPartition::Validation
                && report.level
                    == decision
                        .metric_level
                        .unwrap_or(selected_output.binding.prediction_level)
                && (report.level != PredictionLevel::Group
                    || report.grouping_key
                        == self.effective_plan.campaign.aggregation_policy.grouping_key)
                && report.fold_id.as_ref().is_some_and(|fold| fold.as_str() == ranking_fold)
        }) {
            let variant_id = report.variant_id.clone().ok_or_else(|| {
                DagMlError::CampaignValidation(
                    "selection output average report has no variant_id".to_string(),
                )
            })?;
            if reports_by_variant
                .insert(variant_id, report.clone())
                .is_some()
            {
                return contract_error(
                    "training outcome has multiple selection average reports for one variant",
                );
            }
        }
        let expected_variants = self
            .effective_plan
            .variants
            .iter()
            .map(|variant| &variant.variant_id)
            .collect::<BTreeSet<_>>();
        let failed = self.score_set.failed_variants.iter();
        let failed = failed.map(|variant| &variant.variant_id);
        let failed = failed.collect::<BTreeSet<_>>();
        let covered = reports_by_variant.keys().chain(failed.iter().copied());
        if covered.collect::<BTreeSet<_>>() != expected_variants {
            return contract_error(
                "training outcome selection reports do not exactly cover plan variants",
            );
        }
        // Candidates follow the declared variant order, which breaks ties when
        // the signed graph asks for it.
        let uncompared = self.diagnostics.get(crate::common_rows::UNCOMPARED_ROWS);
        let uncompared = uncompared
            .map(BTreeSet::<SampleId>::deserialize)
            .transpose()?;
        let mut averages = BTreeMap::new();
        let mut ranked = BTreeMap::new();
        if uncompared.is_some() {
            averages.insert(&self.selected_variant_id, &self.oof_averages);
            for other in &self.variant_oof_averages {
                averages.insert(&other.variant_id, &other.oof_averages);
            }
            for candidate in &decision.ranked_candidates {
                ranked.entry(candidate.candidate_id.as_str()).or_insert(candidate.score);
            }
        }
        let candidates = self
            .effective_plan
            .variants
            .iter()
            // A variant that leaves the comparison is not ranked.
            .filter(|variant| !failed.contains(&variant.variant_id))
            .filter_map(|variant| reports_by_variant.remove_entry(&variant.variant_id))
            .map(|(variant_id, report)| {
                let report = match &uncompared {
                    Some(left) => Self::compared_report(
                        decision, report, left, kinds,
                        averages.get(&variant_id).map_or(&[][..], |v| v.as_slice()),
                        ranked.get(variant_id.as_str()).copied(),
                    )?,
                    None => report,
                };
                report.into_candidate_score(variant_id.as_str())
            })
            .collect::<Result<Vec<_>>>()?;
        let reconstructed = crate::selection::rank_candidates(
            &SelectionPolicy {
                id: decision.policy_id.clone(),
                metric: ranking,
                required_metric_level: decision.metric_level,
                require_finite: true,
                evaluation_scope: decision.evaluation_scope,
                refit_slot_plan: decision.refit_slot_plan.clone(),
                requested_rank: decision.requested_rank,
                stacking_fit_contract: None,
                reduction_id: decision.reduction_id.clone(),
            },
            &candidates,
            operator_union.is_some()
                && crate::selection::ties_follow_declaration(
                    &self.effective_plan.graph_plan.graph.metadata,
                ),
        )?;
        if &reconstructed != decision {
            return contract_error(
                "training outcome SELECT decision does not equal ranking reconstructed from scores",
            );
        }
        Ok(())
    }

    /// The score that ranks a variant when the comparison leaves the rows `left` out. A score by
    /// independent unit needs the relations of the data, `rmse_scaled` needs the scales, a metric
    /// of the host needs the host, and folds that hold a row out several times need each of its
    /// predictions. An outcome holds none of them: the score is the one of the decision.
    fn compared_report(
        decision: &SelectionDecision,
        mut report: RegressionMetricReport,
        left: &BTreeSet<SampleId>,
        kinds: &crate::runtime::TrainingScoreKinds,
        averages: &[OofAverageBlock],
        score: Option<f64>,
    ) -> Result<RegressionMetricReport> {
        let metric = RegressionMetricKind::from_name(&decision.metric_name);
        let metric = metric.filter(|metric| *metric != RegressionMetricKind::RmseScaled);
        let averaged = report.level == PredictionLevel::Sample
            && report.fold_id.as_ref().is_some_and(|fold| fold.as_str() == "avg");
        let Some(metric) = metric.filter(|_| averaged) else {
            if let Some(value) = score {
                report.undefined_metrics.remove(&decision.metric_name);
                report.metrics.insert(decision.metric_name.clone(), value);
            }
            return Ok(report);
        };
        let average = averages.iter().find(|average| {
            let own = &average.predictions;
            own.level == report.level
                && own.producer_node == report.producer_node
                && own.producer_port == report.producer_port
                && own.fold_id == report.fold_id
        });
        let Some(average) = average else {
            return contract_error("a compared variant has no predictions for the common rows");
        };
        let binary = crate::runtime::ScoreMetrics::Typed(kinds)
            .binary_targets(&average.predictions.producer_node);
        let scoring = crate::metrics::Scoring::from(&[metric][..]);
        crate::runtime::score_without_rows(average, left, &scoring, binary, None)
    }

    fn validate_refit(&self) -> Result<()> {
        match (self.refit.requested, self.refit.status, self.refit.strategy) {
            (true, TrainingRefitStatus::Completed, Some(_)) => {
                if self
                    .outputs
                    .iter()
                    .any(|output| output.binding.prediction_source != PredictionSource::FinalRefit)
                {
                    return contract_error(
                        "completed refit outputs must use final_refit prediction source",
                    );
                }
            }
            (false, TrainingRefitStatus::Skipped, None) => {
                if self
                    .outputs
                    .iter()
                    .any(|output| output.binding.prediction_source == PredictionSource::FinalRefit)
                {
                    return contract_error("no-refit outputs cannot use final_refit");
                }
            }
            _ => return contract_error("training outcome refit state is inconsistent"),
        }
        Ok(())
    }

    fn validate_outputs(&self) -> Result<BTreeSet<NodeId>> {
        if self.outputs.is_empty() {
            return contract_error("training outcome requires at least one bound output");
        }
        let mut previous: Option<&str> = None;
        let mut roots = Vec::new();
        for output in &self.outputs {
            if previous.is_some_and(|value| value >= output.binding.binding_id.as_str()) {
                return contract_error(
                    "training outcome outputs must be strictly sorted by binding_id",
                );
            }
            previous = Some(output.binding.binding_id.as_str());
            output.validate_training_output(&self.effective_plan)?;
            if output.artifact_only || output.refit_test_cohort.is_some() {
                if self.refit.status != TrainingRefitStatus::Completed || !self.refit.requested {
                    return contract_error(
                        "REFIT output fallback requires a completed V2 REFIT outcome",
                    );
                }
                let node_id = &output.binding.node_id;
                let owner = &self.effective_plan.node_plans[node_id].controller_id;
                let artifacts = self
                    .execution_bundle
                    .refit_artifacts
                    .iter()
                    .filter(|record| {
                        record.node_id == *node_id
                            && record.fold_id.is_none()
                            && record.controller_id == *owner
                            && record.artifact.controller_id == *owner
                    })
                    .collect::<Vec<_>>();
                let lineage = self
                    .lineage
                    .iter()
                    .filter(|record| {
                        record.node_id == *node_id
                            && record.phase == Phase::Refit
                            && record.fold_id.is_none()
                            && record.controller_id == *owner
                            && record.variant_id.as_ref() == Some(&self.selected_variant_id)
                    })
                    .collect::<Vec<_>>();
                if artifacts.is_empty()
                    || lineage.len() != 1
                    || artifacts
                        .iter()
                        .any(|record| !lineage[0].artifact_refs.contains(&record.artifact))
                {
                    return contract_error("REFIT output fallback lacks its exact selected fitted artifact and lineage");
                }
                if output.artifact_only
                    && self.score_set.reports.iter().any(|report| {
                        report.producer_node == *node_id
                            && report.partition == PredictionPartition::Test
                            && report.fold_id.is_none()
                    })
                {
                    return contract_error(
                        "artifact-only REFIT cannot hide retained external-test reports",
                    );
                }
                if let Some(cohort) = &output.refit_test_cohort {
                    let influence_ids = self
                        .training_influence
                        .entries
                        .iter()
                        .flat_map(|entry| {
                            entry
                                .physical_sample_ids
                                .iter()
                                .chain(entry.origin_sample_ids.iter())
                        })
                        .collect::<BTreeSet<_>>();
                    if cohort
                        .physical_sample_ids
                        .iter()
                        .chain(cohort.origin_sample_ids.iter())
                        .any(|id| influence_ids.contains(id))
                    {
                        return contract_error(
                            "REFIT Test cohort overlaps signed training influence",
                        );
                    }
                }
            }
            roots.push(output.binding.node_id.clone());
        }
        predictor_closure(&self.effective_plan, roots)
    }

    fn validate_artifacts(&self, closure: &BTreeSet<NodeId>) -> Result<()> {
        if self.execution_bundle.has_final_model() != self.refit.requested {
            return contract_error(
                "a training outcome has the artifacts of a final model exactly when it is refitted",
            );
        }
        let by_fold = self.execution_bundle.all_fold_models()?.is_some();
        if !self.refit.requested && !by_fold {
            if !self.execution_bundle.refit_artifacts.is_empty() {
                return contract_error("no-refit training outcome contains refit artifacts");
            }
            return Ok(());
        }
        let expected_artifact_nodes = closure
            .iter()
            .filter(|node_id| {
                let plan = &self.effective_plan.node_plans[*node_id];
                plan.supported_phases.contains(&Phase::Refit)
                    && plan
                        .controller_capabilities
                        .contains(&ControllerCapability::EmitsArtifacts)
            })
            .cloned()
            .collect::<BTreeSet<_>>();
        let artifact_nodes = self
            .execution_bundle
            .refit_artifacts
            .iter()
            .map(|record| record.node_id.clone())
            .collect::<BTreeSet<_>>();
        if artifact_nodes != expected_artifact_nodes {
            return contract_error(
                "refit artifact nodes do not exactly match predictor closure REFIT artifact emitters",
            );
        }
        for output in &self.outputs {
            if !artifact_nodes.contains(&output.binding.node_id) {
                let output_plan = &self.effective_plan.node_plans[&output.binding.node_id];
                // A native reduction has no fitted state of its own. Its
                // deployable predictor is the validated upstream closure;
                // every REFIT artifact emitter in that closure is checked above.
                let native_stateless_reduction =
                    crate::runtime::merge_reduction_mode(&self.effective_plan, output_plan)
                        .is_some()
                        && !output_plan
                            .controller_capabilities
                            .contains(&ControllerCapability::Stateful)
                        && !output_plan
                            .controller_capabilities
                            .contains(&ControllerCapability::EmitsArtifacts);
                let has_upstream_artifact =
                    predictor_closure(&self.effective_plan, [output.binding.node_id.clone()])?
                        .iter()
                        .any(|node_id| artifact_nodes.contains(node_id));
                if !native_stateless_reduction || !has_upstream_artifact {
                    return contract_error("final output node has no refit artifact or native stateless reduction with fitted upstream artifacts");
                }
            }
        }
        Ok(())
    }

    fn validate_lineage(&self, closure: &BTreeSet<NodeId>) -> Result<()> {
        if self.lineage.is_empty() {
            return contract_error("training outcome requires portable lineage");
        }
        let record_ids = self
            .lineage
            .iter()
            .map(|record| record.record_id.clone())
            .collect::<Vec<_>>();
        if record_ids.windows(2).any(|pair| pair[0] >= pair[1]) {
            return contract_error("training outcome lineage must be sorted by record_id");
        }
        let by_id = self
            .lineage
            .iter()
            .map(|record| (record.record_id.clone(), record))
            .collect::<BTreeMap<_, _>>();
        if by_id.len() != self.lineage.len() {
            return contract_error("training outcome lineage contains duplicate record ids");
        }
        let mut coordinates = BTreeMap::new();
        for record in &self.lineage {
            record.validate()?;
            if record.run_id != self.run_id
                || record.variant_id.as_ref() != Some(&self.selected_variant_id)
                || !closure.contains(&record.node_id)
            {
                return contract_error(
                    "training outcome lineage run, variant, or predictor closure is inconsistent",
                );
            }
            if !matches!(record.phase, Phase::FitCv | Phase::Select | Phase::Refit) {
                return contract_error("training outcome lineage contains a non-training phase");
            }
            let plan = &self.effective_plan.node_plans[&record.node_id];
            let expected_params = match &self.native_fold_hpo_state {
                Some(state)
                    if record.phase == Phase::FitCv && record.node_id == state.target_node_id =>
                {
                    state.cv_params_fingerprint(record.fold_id.as_ref().ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "fold HPO CV lineage lacks external fold".into(),
                        )
                    })?)?
                }
                _ if record.phase == Phase::FitCv => {
                    stable_json_fingerprint(&crate::dsl::fold_params(
                        &self.effective_plan,
                        &self.selected_variant_id,
                        plan,
                        record.fold_id.as_ref(),
                        &self.fold_searches,
                    )?)?
                }
                _ => plan.params_fingerprint.clone(),
            };
            if record.controller_id != plan.controller_id
                || record.controller_version != plan.controller_version
                || record.params_fingerprint != expected_params
            {
                return contract_error("training outcome lineage does not match node plan");
            }
            let key = (record.phase, record.fold_id.clone(), record.node_id.clone());
            if coordinates.insert(key, record).is_some() {
                return contract_error("training outcome lineage duplicates phase/fold/node");
            }
            if record
                .input_lineage
                .iter()
                .any(|input| !by_id.contains_key(input))
            {
                return contract_error("training outcome lineage references an unknown input");
            }
        }
        validate_lineage_coordinates(self, closure, &coordinates)
    }
}
