use super::*;

#[test]
fn fit_view_spec_drops_excluded_samples_while_validation_keeps_them() {
    // `exclude` drops outlier samples from the TRAINING view spec (not just the
    // materialized view) but keeps them in validation/predict so OOF/test
    // coverage stays complete. three_fold_stress_set: s0..s5; fold:0
    // validation=[s0,s3], train=[s1,s2,s4,s5]. Exclude s2.
    let node_id = NodeId::new("node:model").unwrap();
    let binding = data_binding(&node_id);
    assert!(
        !binding.view_policy.include_excluded,
        "default policy must not include excluded rows"
    );
    let fold_set = three_fold_stress_set();
    let fold_id = fold_set.folds[0].fold_id.clone();
    let excluded: BTreeSet<SampleId> = [SampleId::new("s2").unwrap()].into_iter().collect();
    let empty: BTreeSet<SampleId> = BTreeSet::new();

    let fold_scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: None,
        variant: None,
        fold_id: Some(fold_id),
        seed_root: None,
    };

    // (a) Excluded sample is ABSENT from the TRAINING view spec sample_ids,
    // while the other train samples remain.
    let train_view = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &fold_scope,
        DataRequestPartition::FoldTrain,
        None,
        DataViewRole::Fit,
        &excluded,
    )
    .unwrap();
    assert!(
        !train_view.include_excluded,
        "fit view must not include excluded rows"
    );
    let train_ids = train_view.sample_ids.as_ref().unwrap();
    assert!(
        !train_ids.contains(&SampleId::new("s2").unwrap()),
        "excluded s2 must be dropped from the training spec sample_ids"
    );
    assert!(
        train_ids.contains(&SampleId::new("s1").unwrap())
            && train_ids.contains(&SampleId::new("s4").unwrap())
            && train_ids.contains(&SampleId::new("s5").unwrap()),
        "non-excluded train samples must remain"
    );

    // Validation read keeps every validation sample and flags include_excluded.
    let validation_view = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &fold_scope,
        DataRequestPartition::FoldValidation,
        None,
        DataViewRole::NonFit,
        &excluded,
    )
    .unwrap();
    assert!(
        validation_view.include_excluded,
        "validation read must keep excluded rows so they are still validated"
    );
    assert_eq!(
        validation_view.sample_ids,
        Some(vec![
            SampleId::new("s0").unwrap(),
            SampleId::new("s3").unwrap()
        ]),
        "validation spec is unfiltered by exclusion"
    );

    // FullTrain (refit) is a fit read: drops the excluded sample from the
    // full-train spec.
    let full_scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    let full_train_view = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &full_scope,
        DataRequestPartition::FullTrain,
        None,
        DataViewRole::Fit,
        &excluded,
    )
    .unwrap();
    assert!(!full_train_view.include_excluded);
    assert!(
        !full_train_view
            .sample_ids
            .as_ref()
            .unwrap()
            .contains(&SampleId::new("s2").unwrap()),
        "refit training spec drops excluded s2"
    );

    // Predict read keeps excluded; sample_ids stays None (whole dataset).
    let predict_scope = PhaseScope {
        phase: Phase::Predict,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    let predict_view = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &predict_scope,
        DataRequestPartition::Predict,
        None,
        DataViewRole::NonFit,
        &empty,
    )
    .unwrap();
    assert!(
        predict_view.include_excluded,
        "predict read must keep excluded rows so they are still predicted"
    );
}

#[test]
fn refit_fit_view_attests_augmented_resubstitution_opt_in() {
    let node_id = NodeId::new("node:model").unwrap();
    let mut binding = data_binding(&node_id);
    let fold_set = three_fold_stress_set();
    let scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    let excluded = BTreeSet::new();
    let default_view = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &scope,
        DataRequestPartition::FullTrain,
        None,
        DataViewRole::Fit,
        &excluded,
    )
    .unwrap();
    assert_eq!(
        default_view.extra["include_augmented_refit_predictions"],
        false
    );

    binding.view_policy.include_augmented_refit_predictions = true;
    let opted_view = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &scope,
        DataRequestPartition::FullTrain,
        None,
        DataViewRole::Fit,
        &excluded,
    )
    .unwrap();
    assert!(opted_view.include_augmented);
    assert_eq!(
        opted_view.extra["include_augmented_refit_predictions"],
        true
    );
    assert_eq!(opted_view.sample_ids, default_view.sample_ids);
}

#[test]
fn cv_augmented_train_predictions_are_fold_declared_and_never_oof() {
    let node_id = NodeId::new("node:model").unwrap();
    let mut binding = data_binding(&node_id);
    let fold_id = FoldId::new("fold:0").unwrap();
    let origin = SampleId::new("s1").unwrap();
    let child = SampleId::new("child:fold0").unwrap();
    let other_fold_child = SampleId::new("child:fold1").unwrap();
    binding.view_policy.include_augmented_cv_train_predictions = true;
    binding
        .view_policy
        .augmented_cv_train_prediction_ids_by_fold
        .insert(fold_id.clone(), vec![child.clone()]);
    let scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: None,
        variant: None,
        fold_id: Some(fold_id.clone()),
        seed_root: None,
    };
    let view = data_view_for_partition(
        &binding,
        Some(&three_fold_stress_set()),
        &scope,
        DataRequestPartition::FoldTrain,
        None,
        DataViewRole::Fit,
        &BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(
        view.extra["augmented_cv_train_prediction_ids"],
        json!(["child:fold0"])
    );
    let mut base =
        crate::relation::SampleRelation::new(ObservationId::new("s1").unwrap(), origin.clone());
    base.origin_sample_id = None;
    let make_child = |id: &SampleId| {
        let mut relation = crate::relation::SampleRelation::new(
            ObservationId::new(id.as_str()).unwrap(),
            origin.clone(),
        );
        relation.origin_sample_id = Some(origin.clone());
        relation.is_augmented = true;
        relation
    };
    let relations = Relations::from(crate::relation::SampleRelationSet {
        records: vec![base, make_child(&child), make_child(&other_fold_child)],
    });
    validate_cv_augmented_train_prediction_view(&view, &relations).unwrap();

    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    task.fold_id = Some(fold_id.clone());
    task.data_views.insert("data:x".to_string(), view);
    let mut prediction = PredictionBlock {
        prediction_id: None,
        producer_node: task.node_plan.node_id.clone(),
        producer_port: Some("prediction".to_string()),
        partition: PredictionPartition::Train,
        fold_id: Some(fold_id),
        sample_ids: vec![origin, child],
        values: vec![vec![1.0], vec![1.1]].into(),
        target_names: vec!["y".to_string()],
    };
    validate_prediction_scope(&prediction, &task).unwrap();
    prediction.sample_ids.push(other_fold_child);
    prediction.values.push(vec![1.2]);
    assert!(validate_prediction_scope(&prediction, &task)
        .unwrap_err()
        .to_string()
        .contains("outside its fold-train data view"));
    prediction.partition = PredictionPartition::TrainPool;
    assert!(validate_prediction_scope(&prediction, &task).is_err());
}

#[test]
fn data_view_extra_carries_source_index_metadata() {
    let node_id = NodeId::new("node:model").unwrap();
    let mut binding = data_binding(&node_id);
    binding.source_ids = vec!["nir".to_string(), "chem".to_string()];
    binding.metadata.insert(
        SOURCE_INDEX_METADATA_KEY.to_string(),
        json!({
            "nir": 0,
            "chem": 1
        }),
    );
    binding.validate().unwrap();
    let empty: BTreeSet<SampleId> = BTreeSet::new();
    let scope = PhaseScope {
        phase: Phase::Predict,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };

    let view = data_view_for_partition(
        &binding,
        None,
        &scope,
        DataRequestPartition::Predict,
        None,
        DataViewRole::NonFit,
        &empty,
    )
    .unwrap();

    assert_eq!(
        view.extra.get(SOURCE_INDEX_METADATA_KEY),
        Some(&json!({"nir": 0, "chem": 1}))
    );
}

#[test]
fn feature_axes_are_validated_and_carried_to_source_views() {
    let node_id = NodeId::new("node:model").unwrap();
    let mut binding = data_binding(&node_id);
    binding.source_ids = vec!["nir".to_string(), "chem".to_string()];
    binding.metadata.insert(
        crate::data::FEATURE_AXES_METADATA_KEY.to_string(),
        json!({"nir": ["1000", "1100"], "chem": ["a", "b", "c"]}),
    );
    binding.validate().unwrap();
    let scope = PhaseScope {
        phase: Phase::Predict,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    let view = data_view_for_partition(
        &binding,
        None,
        &scope,
        DataRequestPartition::Predict,
        None,
        DataViewRole::NonFit,
        &BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(
        view.extra.get(crate::data::FEATURE_AXES_METADATA_KEY),
        Some(&json!({"nir": ["1000", "1100"], "chem": ["a", "b", "c"]})),
    );
    binding.metadata.insert(
        crate::data::FEATURE_AXES_METADATA_KEY.to_string(),
        json!({"nir": ["1000", "1100"]}),
    );
    binding.validate().unwrap();
    binding.metadata.insert(
        crate::data::FEATURE_AXES_METADATA_KEY.to_string(),
        json!({"unknown": ["1000", "1100"]}),
    );
    assert!(binding.validate().is_err());
}

#[test]
fn by_source_data_view_uses_branch_source_ids() {
    use crate::data::{BranchViewMode, BranchViewPlan, DataViewSelector};

    let node_id = NodeId::new("node:model").unwrap();
    let mut binding = data_binding(&node_id);
    binding.source_ids = vec!["nir".to_string(), "chem".to_string()];
    let branch_view = BranchViewPlan {
        view_id: "branch_view:chem".to_string(),
        branch_id: "branch:chem".to_string(),
        mode: BranchViewMode::BySource,
        selector: DataViewSelector {
            source_ids: vec!["chem".to_string()],
            ..Default::default()
        },
        allow_overlap: false,
        metadata: BTreeMap::new(),
    };
    let empty: BTreeSet<SampleId> = BTreeSet::new();
    let scope = PhaseScope {
        phase: Phase::Predict,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };

    let view = data_view_for_partition(
        &binding,
        None,
        &scope,
        DataRequestPartition::Predict,
        Some(&branch_view),
        DataViewRole::NonFit,
        &empty,
    )
    .unwrap();

    assert_eq!(view.source_ids, Some(vec!["chem".to_string()]));
    assert_eq!(view.branch_view.as_ref(), Some(&branch_view));

    let invalid_branch_view = BranchViewPlan {
        view_id: "branch_view:raman".to_string(),
        branch_id: "branch:raman".to_string(),
        selector: DataViewSelector {
            source_ids: vec!["raman".to_string()],
            ..Default::default()
        },
        ..branch_view
    };
    let error = data_view_for_partition(
        &binding,
        None,
        &scope,
        DataRequestPartition::Predict,
        Some(&invalid_branch_view),
        DataViewRole::NonFit,
        &empty,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("outside data binding source_ids"),
        "unexpected: {error}"
    );
}

#[test]
fn fit_influence_row_weights_match_post_exclusion_training_spec() {
    // (b) equal_sample_influence_weights row_weights length must equal the
    // post-exclusion training view, not the pre-exclusion fold train set.
    let node_id = NodeId::new("node:model").unwrap();
    let binding = data_binding(&node_id);
    let fold_set = three_fold_stress_set(); // s0..s5
    let fold_id = fold_set.folds[0].fold_id.clone();
    let train_len = fold_set.folds[0].train_sample_ids.len();
    assert!(train_len >= 2, "need a multi-sample train fold");
    let dropped = fold_set.folds[0].train_sample_ids[0].clone();
    let excluded: BTreeSet<SampleId> = [dropped.clone()].into_iter().collect();

    let scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: None,
        variant: None,
        fold_id: Some(fold_id),
        seed_root: None,
    };
    let train_view = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &scope,
        DataRequestPartition::FoldTrain,
        None,
        DataViewRole::Fit,
        &excluded,
    )
    .unwrap();
    let spec_len = train_view.sample_ids.as_ref().unwrap().len();
    assert_eq!(
        spec_len,
        train_len - 1,
        "training spec must drop exactly the one excluded sample"
    );
    assert!(!train_view.sample_ids.as_ref().unwrap().contains(&dropped));

    let mut data_views = BTreeMap::new();
    data_views.insert("x".to_string(), train_view);
    let weights = equal_sample_influence_weights(&data_views).expect("weights derived");
    assert_eq!(
        weights.len(),
        spec_len,
        "row_weights length must equal the post-exclusion training spec"
    );
}

/// Provider resolving one relation set whose `excluded` bit marks `s2`.
pub(super) struct ExcludedRelationProvider {
    pub(super) owner: ControllerId,
    pub(super) relations: Relations,
}

impl ExcludedRelationProvider {
    pub(super) fn new() -> Self {
        let records = (0..6)
            .map(|index| {
                let mut record = SampleRelation::new(
                    ObservationId::new(format!("obs.s{index}")).unwrap(),
                    SampleId::new(format!("s{index}")).unwrap(),
                );
                record.excluded = index == 2;
                record
            })
            .collect();
        Self {
            owner: ControllerId::new("controller:data.excluded").unwrap(),
            relations: Relations::from(SampleRelationSet { records }),
        }
    }
}

impl RuntimeDataProvider for ExcludedRelationProvider {
    fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
        Ok(HandleRef {
            handle: 91,
            kind: HandleKind::Data,
            owner_controller: self.owner.clone(),
        })
    }

    fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
        Ok(HandleRef {
            handle: 92,
            kind: HandleKind::DataView,
            owner_controller: self.owner.clone(),
        })
    }

    fn coordinator_relations(
        &self,
        _binding: &crate::data::DataBinding,
    ) -> Result<Option<Relations>> {
        Ok(Some(self.relations.clone()))
    }
}

/// The scheduler-created data views of `model:pls` for one phase scope, over
/// `three_fold_stress_set` (s0..s5; fold:0 validation=[s0,s3], train=[s1,s2,s4,s5])
/// with relation-excluded `s2` and the given fold-train exclusion authority.
fn excluded_relation_views(
    train_exclusion: FoldTrainExclusion,
    phase: Phase,
    fold_id: Option<&str>,
) -> BTreeMap<String, DataProviderViewSpec> {
    let mut fold_set = three_fold_stress_set();
    fold_set.train_exclusion = train_exclusion;
    let model_id = NodeId::new("model:pls").unwrap();
    let mut campaign = oof_edge_campaign();
    campaign.split_invocation.as_mut().unwrap().fold_set = Some(fold_set.into());
    campaign.data_bindings = BTreeMap::from([(model_id.clone(), vec![data_binding(&model_id)])]);
    let plan = build_execution_plan(
        "plan:fold.train.exclusion",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let provider = ExcludedRelationProvider::new();
    let resources = PhaseScopeResources {
        data_provider: Some(&provider),
        ..Default::default()
    };
    collect_input_handles(
        &plan,
        plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &resources,
        &RunContext::new(RunId::new("run:fold.train.exclusion").unwrap(), Some(11)),
        &PhaseScope {
            phase,
            variant_id: Some(VariantId::new("variant:base").unwrap()),
            variant: None,
            fold_id: fold_id.map(|id| FoldId::new(id).unwrap()),
            seed_root: Some(11),
        },
    )
    .unwrap()
    .data_views
}

fn view_ids(view: &DataProviderViewSpec) -> Vec<&str> {
    view.sample_ids
        .as_ref()
        .unwrap()
        .iter()
        .map(SampleId::as_str)
        .collect()
}

#[test]
fn relations_mode_drops_relation_excluded_samples_from_fold_train_and_refit() {
    let fit_cv =
        excluded_relation_views(FoldTrainExclusion::Relations, Phase::FitCv, Some("fold:0"));
    let train = &fit_cv["data:x"];
    assert_eq!(train.partition, DataRequestPartition::FoldTrain);
    assert_eq!(view_ids(train), ["s1", "s4", "s5"]);
    assert!(!train.include_excluded);
    let validation = &fit_cv["data:x:validation"];
    assert_eq!(view_ids(validation), ["s0", "s3"]);
    assert!(validation.include_excluded);

    let refit = excluded_relation_views(FoldTrainExclusion::Relations, Phase::Refit, None);
    let refit = &refit["data:x"];
    assert_eq!(refit.partition, DataRequestPartition::FullTrain);
    assert_eq!(view_ids(refit), ["s0", "s1", "s3", "s4", "s5"]);
    assert!(!refit.include_excluded);
}

#[test]
fn fold_local_mode_trains_on_listed_fold_rows_but_refit_still_excludes() {
    // The host kept relation-excluded s2 in fold:0's train list (its fold-local
    // filter, fitted on fold:0's train only, accepted it): FIT_CV trains on it.
    let fit_cv =
        excluded_relation_views(FoldTrainExclusion::FoldLocal, Phase::FitCv, Some("fold:0"));
    let train = &fit_cv["data:x"];
    assert_eq!(train.partition, DataRequestPartition::FoldTrain);
    assert_eq!(view_ids(train), ["s1", "s2", "s4", "s5"]);
    assert!(
        train.include_excluded,
        "the provider must not re-filter the authoritative fold list"
    );
    let validation = &fit_cv["data:x:validation"];
    assert_eq!(view_ids(validation), ["s0", "s3"]);
    assert!(validation.include_excluded);
    // Row weights follow the authoritative fold list.
    assert_eq!(
        equal_sample_influence_weights(&fit_cv).unwrap().len(),
        4,
        "row weights cover every fold-local training row"
    );

    // The relation bit still removes s2 from the REFIT training cohort.
    let refit = excluded_relation_views(FoldTrainExclusion::FoldLocal, Phase::Refit, None);
    let refit = &refit["data:x"];
    assert_eq!(refit.partition, DataRequestPartition::FullTrain);
    assert_eq!(view_ids(refit), ["s0", "s1", "s3", "s4", "s5"]);
    assert!(!refit.include_excluded);
}

#[test]
fn fold_local_mode_does_not_relax_non_fold_train_fit_reads() {
    // An unsafe FIT_CV fit on the validation partition is not a fold-train
    // read, so relation exclusions still narrow it under `fold_local`.
    let node_id = NodeId::new("node:model").unwrap();
    let mut binding = data_binding(&node_id);
    binding.view_policy.fit_partition = DataRequestPartition::FoldValidation;
    let mut fold_set = three_fold_stress_set();
    fold_set.train_exclusion = FoldTrainExclusion::FoldLocal;
    let excluded = BTreeSet::from([SampleId::new("s0").unwrap()]);
    let scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: None,
        variant: None,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        seed_root: None,
    };
    let view = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &scope,
        DataRequestPartition::FoldValidation,
        None,
        DataViewRole::Fit,
        &excluded,
    )
    .unwrap();
    assert_eq!(view_ids(&view), ["s3"]);
    assert!(!view.include_excluded);
}

/// Relations s0..s5 (`s2` has a missing target, declared on the fold set by the
/// host) and an inference cohort that asks to PREDICT `s2`.
struct TargetMissingRelationProvider {
    owner: ControllerId,
    relations: Relations,
    cohort: PredictCohort,
}

impl TargetMissingRelationProvider {
    fn new() -> Self {
        let records = (0..6)
            .map(|index| {
                SampleRelation::new(
                    ObservationId::new(format!("obs.s{index}")).unwrap(),
                    SampleId::new(format!("s{index}")).unwrap(),
                )
            })
            .collect();
        let cohort = PredictCohort::from_relations(
            PredictCohortRole::Inference,
            Relations::from(SampleRelationSet {
                records: vec![SampleRelation::new(
                    ObservationId::new("obs.s2").unwrap(),
                    SampleId::new("s2").unwrap(),
                )],
            }),
            vec!["y".into()],
            "d".repeat(64),
            None,
        )
        .unwrap();
        Self {
            owner: ControllerId::new("controller:data.target_missing").unwrap(),
            relations: Relations::from(SampleRelationSet { records }),
            cohort,
        }
    }
}

impl RuntimeDataProvider for TargetMissingRelationProvider {
    fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
        Ok(HandleRef {
            handle: 93,
            kind: HandleKind::Data,
            owner_controller: self.owner.clone(),
        })
    }

    fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
        Ok(HandleRef {
            handle: 94,
            kind: HandleKind::DataView,
            owner_controller: self.owner.clone(),
        })
    }

    fn coordinator_relations(
        &self,
        _binding: &crate::data::DataBinding,
    ) -> Result<Option<Relations>> {
        Ok(Some(self.relations.clone()))
    }

    fn predict_cohort(
        &self,
        _binding: &crate::data::DataBinding,
        phase: Phase,
    ) -> Result<Option<PredictCohort>> {
        Ok((phase == Phase::Predict).then(|| self.cohort.clone()))
    }
}

/// Records every model task's views and emits validation predictions plus
/// `y_true` (the sample index) for exactly the validation view it was given.
/// With `leak`, it also emits a validation block for `leak`, which the runtime
/// must refuse even when the task carries no data view to check it against.
struct TargetMissingProbeController {
    id: ControllerId,
    observed: Arc<Mutex<Vec<NodeTask>>>,
    leak: Option<SampleId>,
}

impl RuntimeController for TargetMissingProbeController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        self.observed.lock().unwrap().push(task.clone());
        let mut predictions = Vec::new();
        let mut regression_targets = Vec::new();
        if let Some(validation) = validation_view_sample_ids(task) {
            let sample_ids = validation.into_iter().collect::<Vec<_>>();
            let y_true = sample_ids
                .iter()
                .map(|sample_id| vec![sample_id.as_str()[1..].parse::<f64>().unwrap()])
                .collect::<Vec<_>>();
            predictions.push(PredictionBlock {
                prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: task.fold_id.clone(),
                sample_ids: sample_ids.clone(),
                values: y_true.iter().map(|row| vec![row[0] + 0.5]).collect(),
                target_names: vec!["y".to_string()],
            });
            regression_targets.push(crate::metrics::RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: sample_ids
                    .into_iter()
                    .map(crate::aggregation::PredictionUnitId::Sample)
                    .collect(),
                values: y_true.into(),
                target_names: vec!["y".to_string()],
            });
        }
        if let Some(leak) = &self.leak {
            predictions.push(PredictionBlock {
                prediction_id: Some(format!("pred:{}:leak", task.node_plan.node_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: task.fold_id.clone(),
                sample_ids: vec![leak.clone()],
                values: vec![vec![0.0]].into(),
                target_names: vec!["y".to_string()],
            });
        }
        let fold_label = task
            .fold_id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| "nofold".to_string());
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: Vec::new(),
            consumed_data_views: BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([(
                "pred".to_string(),
                HandleRef {
                    handle: 95,
                    kind: HandleKind::Data,
                    owner_controller: self.id.clone(),
                },
            )]),
            predictions,
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations: Vec::new(),
            shape_deltas: Vec::new(),
            artifacts: Vec::new(),
            artifact_handles: BTreeMap::new(),
            fit_influence_diagnostics: Vec::new(),
            regression_targets,
            procedure_results: Vec::new(),
            operator_elapsed_ns: None,
            rows_without_prediction: Default::default(),
            lineage: LineageRecord {
                record_id: LineageId::new(format!(
                    "lineage:{}:{:?}:{fold_label}:target_missing",
                    task.node_plan.node_id, task.phase
                ))
                .unwrap(),
                run_id: task.run_id.clone(),
                node_id: task.node_plan.node_id.clone(),
                phase: task.phase,
                controller_id: self.id.clone(),
                controller_version: task.node_plan.controller_version.clone(),
                variant_id: task.variant_id.clone(),
                fold_id: task.fold_id.clone(),
                branch_path: task.branch_path.clone(),
                input_lineage: Vec::new(),
                artifact_refs: Vec::new(),
                params_fingerprint: task.node_plan.params_fingerprint.clone(),
                data_model_shape_fingerprint: None,
                aggregation_policy_fingerprint: None,
                seed: task.seed,
                unsafe_flags: BTreeSet::new(),
                metrics: BTreeMap::new(),
                loss_attestations: Vec::new(),
                early_stopping_records: Vec::new(),
                fit_observation: None,
                target_domain: None,
            },
        })
    }
}

fn target_missing_plan(fold_set: FoldSet) -> ExecutionPlan {
    let model_id = NodeId::new("model:pls").unwrap();
    let mut campaign = oof_edge_campaign();
    campaign.split_invocation.as_mut().unwrap().fold_set = Some(fold_set.into());
    campaign.data_bindings = BTreeMap::from([(model_id.clone(), vec![data_binding(&model_id)])]);
    build_execution_plan(
        "plan:target.missing",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap()
}

fn target_missing_views(
    plan: &ExecutionPlan,
    provider: &TargetMissingRelationProvider,
    phase: Phase,
) -> BTreeMap<String, DataProviderViewSpec> {
    let model_id = NodeId::new("model:pls").unwrap();
    let resources = PhaseScopeResources {
        data_provider: Some(provider),
        ..Default::default()
    };
    collect_input_handles(
        plan,
        plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &resources,
        &RunContext::new(RunId::new("run:target.missing").unwrap(), Some(11)),
        &PhaseScope {
            phase,
            variant_id: Some(VariantId::new("variant:base").unwrap()),
            variant: None,
            fold_id: None,
            seed_root: Some(11),
        },
    )
    .unwrap()
    .data_views
}

#[test]
fn target_missing_samples_never_train_validate_or_score_but_stay_predictable() {
    // three_fold_stress_set: s0..s5; fold:2 validation=[s2,s5]. `s2` has no target.
    let s2 = SampleId::new("s2").unwrap();
    let fold_set = three_fold_stress_set()
        .exclude_target_missing(&BTreeSet::from([s2.clone()]))
        .unwrap();
    assert_eq!(fold_set.target_missing_sample_ids, vec![s2.clone()]);
    let plan = target_missing_plan(fold_set);
    assert_eq!(
        plan.fold_set
            .as_ref()
            .unwrap()
            .target_missing_sample_ids
            .len(),
        1,
        "the exclusion and its count are recorded in the plan lineage"
    );
    let provider = TargetMissingRelationProvider::new();
    // The relation authority still lists `s2`; the fold set declares it outside CV.
    crate::admit_fold_set(
        plan.fold_set.as_ref().unwrap(),
        Some(&provider.relations),
        &[],
    )
    .unwrap();

    // FIT_CV: never trained, never validated, never scored.
    let observed = Arc::new(Mutex::new(Vec::new()));
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(TargetMissingProbeController {
            id: ControllerId::new("controller:model").unwrap(),
            observed: observed.clone(),
            leak: None,
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:target.missing.cv").unwrap(), Some(11));
    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();
    let tasks = observed.lock().unwrap();
    assert_eq!(tasks.len(), 3);
    let mut validated = BTreeSet::new();
    for task in tasks.iter() {
        let train = &task.data_views["data:x"];
        assert_eq!(train.partition, DataRequestPartition::FoldTrain);
        assert!(!train.sample_ids.as_ref().unwrap().contains(&s2));
        let validation = &task.data_views["data:x:validation"];
        assert!(!validation.sample_ids.as_ref().unwrap().contains(&s2));
        validated.extend(validation.sample_ids.clone().unwrap());
    }
    assert_eq!(
        validated.iter().map(SampleId::as_str).collect::<Vec<_>>(),
        ["s0", "s1", "s3", "s4", "s5"]
    );
    assert!(ctx
        .prediction_store
        .blocks()
        .iter()
        .all(|block| !block.sample_ids.contains(&s2)));
    let scored_rows = ctx
        .score_collector
        .iter()
        .filter(|report| {
            report.partition == PredictionPartition::Validation
                && report
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| fold.as_str().starts_with("fold:"))
        })
        .map(|report| report.row_count)
        .sum::<usize>();
    assert_eq!(
        scored_rows, 5,
        "OOF/SELECT scores cover only target-observed rows"
    );

    // REFIT: the FullTrain universe is the target-observed fold universe.
    let refit = target_missing_views(&plan, &provider, Phase::Refit);
    assert_eq!(refit["data:x"].partition, DataRequestPartition::FullTrain);
    assert_eq!(view_ids(&refit["data:x"]), ["s0", "s1", "s3", "s4", "s5"]);

    // PREDICT: the target-missing sample remains predictable.
    let predict = target_missing_views(&plan, &provider, Phase::Predict);
    assert_eq!(predict["data:x"].partition, DataRequestPartition::Predict);
    assert_eq!(view_ids(&predict["data:x"]), ["s2"]);
}

#[test]
fn target_missing_rows_in_a_controller_result_are_refused() {
    let s2 = SampleId::new("s2").unwrap();
    let fold_set = three_fold_stress_set()
        .exclude_target_missing(&BTreeSet::from([s2.clone()]))
        .unwrap();
    // No data binding: the model task carries no validation view, so only the
    // fold set's declaration can refuse the leaked row.
    let mut campaign = oof_edge_campaign();
    campaign.split_invocation.as_mut().unwrap().fold_set = Some(fold_set.into());
    campaign.data_bindings = BTreeMap::new();
    campaign.shape_plans = BTreeMap::new();
    let plan = build_execution_plan(
        "plan:target.missing.leak",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(TargetMissingProbeController {
            id: ControllerId::new("controller:model").unwrap(),
            observed: Arc::default(),
            leak: Some(s2.clone()),
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:target.missing.leak").unwrap(), Some(11));
    let error = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::FitCv)
        .unwrap_err();
    let DagMlError::TargetMissing(report) = error else {
        panic!("expected a target-missing refusal, got {error}");
    };
    assert_eq!(report.reason, crate::TargetMissingRefusal::ScoredResult);
    assert_eq!(report.sample_ids, vec!["s2".to_string()]);
    assert!(ctx
        .prediction_store
        .blocks()
        .iter()
        .all(|block| !block.sample_ids.contains(&s2)));

    // Scoring targets are refused too, and test/final rows stay admissible.
    let declared = plan.fold_set.as_ref().unwrap();
    let mut result = NodeResult {
        schema_version: None,
        classification_probabilities: Vec::new(),
        consumed_data_views: BTreeMap::new(),
        node_id: NodeId::new("model:pls").unwrap(),
        outputs: BTreeMap::new(),
        predictions: vec![PredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:pls").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Test,
            fold_id: None,
            sample_ids: vec![s2.clone()],
            values: vec![vec![1.0]].into(),
            target_names: vec!["y".to_string()],
        }],
        observation_predictions: Vec::new(),
        aggregated_predictions: Vec::new(),
        explanations: Vec::new(),
        shape_deltas: Vec::new(),
        artifacts: Vec::new(),
        artifact_handles: BTreeMap::new(),
        fit_influence_diagnostics: Vec::new(),
        regression_targets: Vec::new(),
        procedure_results: Vec::new(),
        operator_elapsed_ns: None,
        rows_without_prediction: Default::default(),
        lineage: ctx
            .lineage
            .records()
            .next()
            .cloned()
            .expect("the transform node recorded lineage before the refusal"),
    };
    result
        .validate_target_missing(declared, None, None)
        .unwrap();
    result
        .regression_targets
        .push(crate::metrics::RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: vec![crate::aggregation::PredictionUnitId::Sample(s2)],
            values: vec![vec![0.0]].into(),
            target_names: vec!["y".to_string()],
        });
    assert!(matches!(
        result.validate_target_missing(declared, None, None),
        Err(DagMlError::TargetMissing(_))
    ));

    // Group units resolve through relations: a group made only of target-missing
    // samples is refused; a group with an observed member is scored as usual.
    result.regression_targets.clear();
    let grouped = |sample: &str, group: &str| {
        let mut record = SampleRelation::new(
            ObservationId::new(format!("obs.{sample}")).unwrap(),
            SampleId::new(sample).unwrap(),
        );
        record.group_id = Some(GroupId::new(group).unwrap());
        record
    };
    let relations = Relations::from(SampleRelationSet {
        records: vec![
            grouped("s2", "g.missing"),
            grouped("s1", "g.mixed"),
            grouped("s2", "g.mixed"),
        ],
    });
    let group_block = |group: &str| crate::aggregation::AggregatedPredictionBlock {
        prediction_id: None,
        producer_node: NodeId::new("model:pls").unwrap(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: None,
        level: PredictionLevel::Group,
        unit_ids: vec![crate::aggregation::PredictionUnitId::Group(
            GroupId::new(group).unwrap(),
        )],
        values: vec![vec![1.0]].into(),
        target_names: vec!["y".to_string()],
    };
    result.aggregated_predictions = vec![group_block("g.mixed")];
    result
        .validate_target_missing(declared, Some(&relations), None)
        .unwrap();
    assert!(
        result
            .validate_target_missing(declared, None, None)
            .is_err(),
        "group rows cannot be checked without relations"
    );
    result.aggregated_predictions = vec![group_block("g.missing")];
    assert!(matches!(
        result.validate_target_missing(declared, Some(&relations), None),
        Err(DagMlError::TargetMissing(_))
    ));

    // Under a statistical grouping key, groups resolve through that relation metadata
    // only; an unrelated `group_id` with the same name neither masks nor blocks them.
    let statistical_key = crate::policy::AggregationGroupingKey::RelationMetadata {
        key: "independent_unit_id".into(),
    };
    let with_unit = |sample: &str, group: &str, unit: &str| {
        let mut record = grouped(sample, group);
        record
            .metadata
            .insert("independent_unit_id".into(), json!(unit));
        record
    };
    let collided = Relations::from(SampleRelationSet {
        records: vec![with_unit("s2", "g.other", "G"), grouped("s1", "G")],
    });
    result.aggregated_predictions = vec![group_block("G")];
    assert!(matches!(
        result.validate_target_missing(declared, Some(&collided), Some(&statistical_key)),
        Err(DagMlError::TargetMissing(_))
    ));
    // Ordinary group aggregation resolves `G` through `group_id` alone: `s1` is observed.
    result
        .validate_target_missing(declared, Some(&collided), None)
        .unwrap();
    let collided = Relations::from(SampleRelationSet {
        records: vec![grouped("s2", "G"), with_unit("s1", "g.other", "G")],
    });
    assert!(matches!(
        result.validate_target_missing(declared, Some(&collided), None),
        Err(DagMlError::TargetMissing(_))
    ));
    result
        .validate_target_missing(declared, Some(&collided), Some(&statistical_key))
        .unwrap();

    // A scored group without attested CV members is refused.
    result.aggregated_predictions = vec![group_block("unit.unknown")];
    assert!(result
        .validate_target_missing(declared, Some(&collided), None)
        .is_err());
    // Group-level scoring of test or final predictions resolves through a predict
    // cohort, not the CV relations, so it is refused under a declaration.
    for partition in [PredictionPartition::Test, PredictionPartition::Final] {
        let mut block = group_block("unit.external");
        block.partition = partition;
        result.aggregated_predictions = vec![block];
        result.regression_targets = vec![crate::metrics::RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Group,
            unit_ids: vec![crate::aggregation::PredictionUnitId::Group(
                GroupId::new("unit.external").unwrap(),
            )],
            values: vec![vec![1.0]].into(),
            target_names: vec!["y".to_string()],
        }];
        assert!(!result.target_missing_needs_relations());
        let error = result
            .validate_target_missing(declared, Some(&collided), None)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("group/target-level scoring targets"),
            "{error}"
        );
    }
    // Targets for another target name never pair with the prediction: no refusal.
    result.regression_targets[0].target_names = vec!["y1".to_string()];
    result.aggregated_predictions[0].target_names = vec!["y2".to_string()];
    result
        .validate_target_missing(declared, Some(&collided), None)
        .unwrap();
    result.regression_targets.clear();

    // Unscored (final) group predictions need no relations.
    let mut final_block = group_block("g.missing");
    final_block.partition = PredictionPartition::Final;
    result.aggregated_predictions = vec![final_block];
    assert!(!result.target_missing_needs_relations());
    result
        .validate_target_missing(declared, None, None)
        .unwrap();
}

#[test]
fn nested_stacking_scopes_keep_the_target_missing_declaration() {
    use crate::fold::KFoldSpec;
    let samples = (1..=12)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect::<Vec<_>>();
    let missing = BTreeSet::from([SampleId::new("s5").unwrap()]);
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split_with_target_missing("outer", &samples, &missing)
    .unwrap();
    let plan = nested_stacking_test_plan(outer, true);
    let stacking = nested_stacking_campaign_plan(&plan).unwrap().unwrap();
    let declared = vec![SampleId::new("s5").unwrap()];
    for scope in &stacking.outer_scopes {
        assert_eq!(
            scope.inner.inner_fold_set.target_missing_sample_ids,
            declared
        );
    }
    let refit = stacking
        .refit_fold_set
        .as_ref()
        .expect("partitioned REFIT OOF");
    assert_eq!(refit.target_missing_sample_ids, declared);
    assert!(!refit.sample_ids.contains(&declared[0]));
}

#[test]
fn target_missing_declarations_refuse_unbounded_fit_views() {
    let fold_set = three_fold_stress_set()
        .exclude_target_missing(&BTreeSet::from([SampleId::new("s2").unwrap()]))
        .unwrap();
    let node_id = NodeId::new("node:model").unwrap();
    let binding = data_binding(&node_id);
    let unbounded = PhaseScope {
        phase: Phase::FitCv,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    let error = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &unbounded,
        DataRequestPartition::FoldTrain,
        None,
        DataViewRole::Fit,
        &BTreeSet::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("unbounded"), "{error}");
    // Without a declaration the historical unbounded view is unchanged.
    data_view_for_partition(
        &binding,
        Some(&three_fold_stress_set()),
        &unbounded,
        DataRequestPartition::FoldTrain,
        None,
        DataViewRole::Fit,
        &BTreeSet::new(),
    )
    .unwrap();
}

#[test]
fn target_missing_declarations_refuse_all_observations_fit_views() {
    let s2 = SampleId::new("s2").unwrap();
    let fold_set = three_fold_stress_set()
        .exclude_target_missing(&BTreeSet::from([s2]))
        .unwrap();
    let model_id = NodeId::new("model:pls").unwrap();
    let mut binding = data_binding(&model_id);
    binding.view_policy.fit_partition = DataRequestPartition::AllObservations;
    binding
        .view_policy
        .unsafe_flags
        .insert(crate::data::DataViewPolicy::ALLOW_FIT_CV_ALL_OBSERVATIONS_VIEW.to_string());
    let mut campaign = oof_edge_campaign();
    campaign.split_invocation.as_mut().unwrap().fold_set = Some(fold_set.into());
    campaign.data_bindings = BTreeMap::from([(model_id, vec![binding])]);
    let error = build_execution_plan(
        "plan:target.missing.all",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("all-observations fit view"),
        "{error}"
    );
}

#[test]
fn exclusion_is_sample_local_across_relation_rows() {
    // (c) A sample with one excluded relation row and one non-excluded row is
    // fully dropped from training (sample-local exclusion).
    let mut base = SampleRelation::new(
        ObservationId::new("obs.s2.base").unwrap(),
        SampleId::new("s2").unwrap(),
    );
    base.excluded = false;
    let mut rep = SampleRelation::new(
        ObservationId::new("obs.s2.rep1").unwrap(),
        SampleId::new("s2").unwrap(),
    );
    rep.excluded = true; // only the second row is excluded
    let kept = SampleRelation::new(
        ObservationId::new("obs.s1.base").unwrap(),
        SampleId::new("s1").unwrap(),
    );
    let relations = Relations::from(SampleRelationSet {
        records: vec![base, rep, kept],
    });
    let excluded = relations.excluded_sample_ids();
    assert!(
        excluded.contains(&SampleId::new("s2").unwrap()),
        "a sample with ANY excluded row is excluded sample-locally"
    );
    assert!(!excluded.contains(&SampleId::new("s1").unwrap()));

    let node_id = NodeId::new("node:model").unwrap();
    let binding = data_binding(&node_id);
    let fold_set = three_fold_stress_set();
    let fold_id = fold_set.folds[0].fold_id.clone(); // train=[s1,s2,s4,s5]
    let scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: None,
        variant: None,
        fold_id: Some(fold_id),
        seed_root: None,
    };
    let train_view = data_view_for_partition(
        &binding,
        Some(&fold_set),
        &scope,
        DataRequestPartition::FoldTrain,
        None,
        DataViewRole::Fit,
        &excluded,
    )
    .unwrap();
    assert!(
        !train_view
            .sample_ids
            .as_ref()
            .unwrap()
            .contains(&SampleId::new("s2").unwrap()),
        "s2 must be fully dropped from training even though one of its rows is not excluded"
    );
}
