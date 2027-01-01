use super::*;
use crate::campaign::stable_json_fingerprint;
use crate::controller_adapter::HostControllerSpec;
use crate::Relations;
use crate::SampleRelationSet;

// These matrices belong to the fixture host. Production coordination never
// materializes or interprets their numeric values.
struct NamedMatrixProvider {
    owner: ControllerId,
    sources: BTreeMap<String, (Vec<SampleId>, Vec<Vec<f64>>)>,
    matrices: std::sync::RwLock<BTreeMap<u64, Vec<Vec<f64>>>>,
    relations: Relations,
    cohort: PredictCohort,
    next_handle: std::sync::atomic::AtomicU64,
    forbid_training_relations: std::sync::atomic::AtomicBool,
    advertise_receipts: std::sync::atomic::AtomicBool,
    reverse_receipt: bool,
}

impl NamedMatrixProvider {
    fn new(reverse_receipt: bool) -> Self {
        let relations = sample_relations(&["s1", "s2"]);
        let cohort = PredictCohort::from_relations(
            PredictCohortRole::Inference,
            sample_relations(&["heldout2", "heldout1"]),
            vec!["y".into()],
            "d".repeat(64),
            None,
        )
        .unwrap();
        Self {
            owner: ControllerId::new("controller:host.named-data").unwrap(),
            sources: BTreeMap::from([
                (
                    "src0".into(),
                    (
                        ids(&["heldout2", "s2", "heldout1", "s1"]),
                        vec![
                            vec![21., 22., 23., 24.],
                            vec![11., 12., 13., 14.],
                            vec![31., 32., 33., 34.],
                            vec![1., 2., 3., 4.],
                        ],
                    ),
                ),
                (
                    "src1".into(),
                    (
                        ids(&["s1", "heldout1", "s2", "heldout2"]),
                        vec![
                            vec![100., 101., 102.],
                            vec![300., 301., 302.],
                            vec![200., 201., 202.],
                            vec![400., 401., 402.],
                        ],
                    ),
                ),
            ]),
            matrices: std::sync::RwLock::new(BTreeMap::new()),
            relations,
            cohort,
            next_handle: std::sync::atomic::AtomicU64::new(100),
            forbid_training_relations: std::sync::atomic::AtomicBool::new(false),
            advertise_receipts: std::sync::atomic::AtomicBool::new(true),
            reverse_receipt,
        }
    }
}

fn ids(values: &[&str]) -> Vec<SampleId> {
    values
        .iter()
        .map(|value| SampleId::new(*value).unwrap())
        .collect()
}

fn sample_relations(values: &[&str]) -> Relations {
    Relations::from(SampleRelationSet {
        records: values
            .iter()
            .map(|value| {
                SampleRelation::new(
                    ObservationId::new(format!("obs:{value}")).unwrap(),
                    SampleId::new(*value).unwrap(),
                )
            })
            .collect(),
    })
}

impl RuntimeDataProvider for NamedMatrixProvider {
    fn generated_views_enabled(&self) -> bool {
        self.advertise_receipts
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
        assert_eq!(request.binding.output_representation, "tabular_numeric");
        assert_eq!(request.binding.source_ids.len(), 1);
        assert!(self.sources.contains_key(&request.binding.source_ids[0]));
        Ok(HandleRef {
            handle: if request.binding.source_ids[0] == "src0" {
                10
            } else {
                20
            },
            kind: HandleKind::Data,
            owner_controller: self.owner.clone(),
        })
    }

    fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
        let source = &request.binding.source_ids[0];
        assert_eq!(
            request.view.source_ids.as_ref(),
            Some(&request.binding.source_ids)
        );
        let (available_ids, values) = &self.sources[source];
        let wanted = request
            .view
            .sample_ids
            .as_ref()
            .expect("native ordered scope IDs");
        let selected = wanted
            .iter()
            .map(|sample| {
                let position = available_ids
                    .iter()
                    .position(|available| available == sample)
                    .unwrap();
                values[position].clone()
            })
            .collect();
        let handle = self.next_handle.load(std::sync::atomic::Ordering::SeqCst);
        self.next_handle
            .store(handle + 1, std::sync::atomic::Ordering::SeqCst);
        self.matrices.write().unwrap().insert(handle, selected);
        Ok(HandleRef {
            handle,
            kind: HandleKind::DataView,
            owner_controller: self.owner.clone(),
        })
    }

    fn make_view_attested(&self, request: &DataViewRequest) -> Result<AttestedDataView> {
        let handle = self.make_view(request)?;
        let mut sample_ids = request.view.sample_ids.clone().unwrap();
        if self.reverse_receipt && request.binding.source_ids[0] == "src1" {
            sample_ids.reverse();
        }
        let content = stable_json_fingerprint(&self.matrices.read().unwrap()[&handle.handle])?;
        Ok(AttestedDataView {
            receipt: Some(DataViewReceipt {
                handle: handle.clone(),
                view_key: request.view_key.clone(),
                sample_ids,
                schema_fingerprint: request.binding.schema_fingerprint.clone(),
                content_fingerprint: content,
            }),
            handle,
        })
    }

    fn coordinator_relations(&self, _binding: &DataBinding) -> Result<Option<Relations>> {
        if self
            .forbid_training_relations
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Err(DagMlError::RuntimeValidation(
                "PREDICT cannot read training relations".into(),
            ));
        }
        Ok(Some(self.relations.clone()))
    }

    fn predict_cohort(
        &self,
        _binding: &DataBinding,
        phase: Phase,
    ) -> Result<Option<PredictCohort>> {
        assert_eq!(phase, Phase::Predict);
        Ok(Some(self.cohort.clone()))
    }
}

fn plan(provider: &NamedMatrixProvider) -> ExecutionPlan {
    let mut contract: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../examples/fixtures/data/model_input_spec_named_dense.json"
    ))
    .unwrap();
    // This fixture host stores both sources in actual float64 matrices.
    contract["ports"][1]["metadata"]["dtype"] = json!("float64");
    let dsl: crate::dsl::PipelineDslSpec = serde_json::from_value(json!({
        "id":"named-runtime", "root_seed":19,
        "split_invocation":{"id":"split:named","fold_set":two_fold_set()},
        "steps":[{"kind":"model","id":"model:named","operator":{"type":"UserModule"},"model_input":contract}]
    })).unwrap();
    let mut compiled = crate::dsl::compile_pipeline_dsl_with_generation(&dsl).unwrap();
    let node = &compiled.graph.nodes[0];
    let mut controller =
        HostControllerSpec::new("controller:host.named-model", "1", NodeKind::Model);
    controller.input_ports = Some(node.ports.inputs.clone());
    controller.output_ports = Some(node.ports.outputs.clone());
    controller.data_requirements =
        Some(node.metadata[crate::dsl::DSL_MODEL_INPUT_METADATA_KEY].clone());
    let mut registry = ControllerRegistry::new();
    registry.register(controller.derive().unwrap()).unwrap();
    compiled.campaign_template.data_bindings.insert(
        node.id.clone(),
        [("nir", "src0"), ("clinical", "src1")]
            .into_iter()
            .map(|(name, source)| {
                let mut binding = data_binding(&node.id);
                binding.input_name = name.into();
                binding.feature_set_id = Some(format!("features:{source}"));
                binding.source_ids = vec![source.into()];
                binding.relation_fingerprint = Some(provider.relations.fingerprint().unwrap());
                binding
            })
            .collect(),
    );
    build_execution_plan(
        "plan:named-runtime",
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .unwrap()
}

fn collect(
    plan: &ExecutionPlan,
    provider: &NamedMatrixProvider,
    phase: Phase,
) -> Result<CollectedInputs> {
    let resources = PhaseScopeResources {
        data_provider: Some(provider),
        ..Default::default()
    };
    let context = RunContext::new(RunId::new("run:named-runtime").unwrap(), Some(19));
    let node = &plan.node_plans[&NodeId::new("model:named").unwrap()];
    collect_input_handles(
        plan,
        node,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &resources,
        &context,
        &PhaseScope {
            phase,
            variant_id: Some(VariantId::new("variant:base").unwrap()),
            variant: None,
            fold_id: (phase == Phase::FitCv).then(|| FoldId::new("fold:0").unwrap()),
            seed_root: Some(19),
        },
    )
}

#[test]
fn named_cv_and_refit_views_align_real_host_matrices_without_cross_source_concat() {
    let provider = NamedMatrixProvider::new(false);
    let plan = plan(&provider);
    let cv = collect(&plan, &provider, Phase::FitCv).unwrap();
    assert_eq!(cv.data_views.len(), 4);
    assert_eq!(cv.data_view_receipts.len(), 4);
    for name in ["nir", "clinical"] {
        assert_eq!(
            cv.data_views[&format!("data:{name}")].sample_ids,
            Some(ids(&["s2"]))
        );
        assert_eq!(
            cv.data_views[&format!("data:{name}:validation")].sample_ids,
            Some(ids(&["s1"]))
        );
    }
    let matrices = provider.matrices.read().unwrap();
    assert_eq!(
        matrices[&cv.handles["data:nir"].handle][0],
        [11., 12., 13., 14.]
    );
    assert_eq!(
        matrices[&cv.handles["data:clinical"].handle][0],
        [200., 201., 202.]
    );
    drop(matrices);
    let refit = collect(&plan, &provider, Phase::Refit).unwrap();
    assert_eq!(refit.data_view_receipts.len(), 2);
    for view in refit.data_views.values() {
        assert_eq!(view.partition, DataRequestPartition::FullTrain);
        assert_eq!(view.sample_ids, Some(ids(&["s1", "s2"])));
    }
    assert!(refit.data_views.keys().all(|key| key != "data:x"));
}

#[test]
fn named_fit_receipts_require_provider_opt_in() {
    let provider = NamedMatrixProvider::new(false);
    let plan = plan(&provider);
    provider
        .advertise_receipts
        .store(false, std::sync::atomic::Ordering::SeqCst);
    for phase in [Phase::FitCv, Phase::Refit] {
        let error = collect(&plan, &provider, phase)
            .err()
            .expect("a receipt-producing provider must advertise scoped views");
        assert!(
            error
                .to_string()
                .contains("generated-view capability and receipt disagree"),
            "unexpected {error}"
        );
    }
}

#[test]
fn named_predict_views_keep_distinct_attestations_and_refuse_reordered_receipt() {
    let provider = NamedMatrixProvider::new(false);
    let plan = plan(&provider);
    provider
        .forbid_training_relations
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let predicted = collect(&plan, &provider, Phase::Predict).unwrap();
    assert_eq!(predicted.data_views.len(), 2);
    assert_eq!(predicted.data_view_receipts.len(), 2);
    let matrices = provider.matrices.read().unwrap();
    let nir = &matrices[&predicted.handles["data:nir"].handle];
    let clinical = &matrices[&predicted.handles["data:clinical"].handle];
    let host_prediction: Vec<_> = nir
        .iter()
        .zip(clinical)
        .map(|(left, right)| left[0] + right[0])
        .collect();
    assert_eq!(host_prediction, [331., 421.]);
    assert_eq!(
        predicted.data_view_receipts["data:nir"].sample_ids,
        ids(&["heldout1", "heldout2"])
    );
    assert_ne!(
        predicted.handles["data:nir"],
        predicted.handles["data:clinical"]
    );
    assert_ne!(
        predicted.data_view_receipts["data:nir"].content_fingerprint,
        predicted.data_view_receipts["data:clinical"].content_fingerprint
    );
    assert_ne!(
        predicted.data_view_receipts["data:nir"].view_key,
        predicted.data_view_receipts["data:clinical"].view_key
    );
    assert!(provider.cohort.target_content_fingerprint.is_none());
    drop(matrices);
    let corrupt = NamedMatrixProvider::new(true);
    corrupt
        .forbid_training_relations
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let error = collect(&plan, &corrupt, Phase::Predict)
        .err()
        .expect("reordered source receipt must fail");
    assert!(
        error.to_string().contains("ordered sample IDs"),
        "unexpected {error}"
    );
}
