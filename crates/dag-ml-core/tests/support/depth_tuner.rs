//! Single-trial controller for exercising native fold studies without a backend.
use dag_ml_core::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub struct DepthTuner(pub ControllerId);

impl RuntimeController for DepthTuner {
    fn controller_id(&self) -> &ControllerId {
        &self.0
    }

    fn invoke(&self, _: &NodeTask) -> Result<NodeResult> {
        panic!("a tuner is never a model task")
    }

    fn admit_native_hpo(&self, _: &ExecutionPlan, operation: &Value) -> Result<()> {
        assert_eq!(
            operation["study"]["search_space"]["parameters"][0]["name"],
            "depth"
        );
        Ok(())
    }

    fn create_tuner_session(
        &self,
        _: &RuntimeHpoCampaignTask,
        context: &RuntimeHpoExecutionContext,
    ) -> Result<Box<dyn RuntimeTunerSession>> {
        let namespace = context.proposal_namespace.as_ref().unwrap();
        let mut variant = context.base_variant.clone();
        variant.choices.insert(
            "native_hpo".into(),
            GenerationChoice {
                label: "trial:1".into(),
                value: json!({"trial_id": 1}),
                param_overrides: vec![GenerationParamOverride {
                    node_id: context.target_node_id.clone(),
                    params: BTreeMap::from([(context.parameter_paths["depth"].clone(), json!(6))]),
                }],
                active_subsequence: None,
            },
        );
        variant.variant_id = VariantId::new(format!("hpo:scope:{namespace}:trial:1"))?;
        variant.fingerprint = stable_json_fingerprint(&(
            &context.base_variant.fingerprint,
            namespace,
            &variant.choices,
            1,
        ))?;
        Ok(Box::new(DepthSession {
            proposal: Some(RuntimeHpoProposal {
                trial_id: 1,
                variant,
            }),
            study: context.study.clone(),
            score: None,
            intermediates: vec![],
        }))
    }
}

struct DepthSession {
    proposal: Option<RuntimeHpoProposal>,
    study: HpoStudyConfig,
    score: Option<f64>,
    intermediates: Vec<HpoIntermediate>,
}

impl RuntimeTunerSession for DepthSession {
    fn trial_history_len(&self) -> Result<u32> {
        Ok(u32::from(self.proposal.is_none()))
    }
    fn ask(&mut self) -> Result<Option<RuntimeHpoProposal>> {
        Ok(self.proposal.take())
    }
    fn report_intermediate(
        &mut self,
        report: RuntimeHpoIntermediate,
    ) -> Result<RuntimeHpoIntermediateOutcome> {
        self.intermediates.push(HpoIntermediate {
            sequence: self.intermediates.len() as i64 + 1,
            step: report.step,
            score: report.score,
            should_prune: false,
        });
        Ok(RuntimeHpoIntermediateOutcome::Continue)
    }
    fn tell(&mut self, id: i64, terminal: RuntimeHpoTerminal) -> Result<()> {
        assert_eq!(id, 1);
        let RuntimeHpoTerminal::Completed { score } = terminal else {
            panic!("{terminal:?}")
        };
        self.score = Some(score);
        Ok(())
    }
    fn incumbent(
        &self,
        variants: &BTreeMap<i64, VariantId>,
    ) -> Result<Option<RuntimeHpoIncumbent>> {
        Ok(Some(RuntimeHpoIncumbent {
            trial_id: 1,
            variant_id: variants[&1].clone(),
            score: self.score.unwrap(),
            metric: "rmse".into(),
            direction: HpoDirection::Minimize,
        }))
    }
    fn terminal_trial_snapshots(
        &self,
        variants: &BTreeMap<i64, VariantId>,
    ) -> Result<Vec<RuntimeHpoTerminalSnapshot>> {
        let depth = HpoTrialParameter {
            name: "depth".into(),
            value: 6.0,
            native_kind: Some(HpoNativeParameterKind::Int),
            active: true,
            integer: true,
            category_type: None,
            category_index: None,
            category_label: None,
        };
        Ok(vec![RuntimeHpoTerminalSnapshot {
            variant_id: Some(variants[&1].clone()),
            trial: HpoTrial {
                id: 1,
                ask_sequence: 1,
                terminal_sequence: Some(1),
                parameter_order: vec![depth.name.clone()],
                parameters: BTreeMap::from([(depth.name.clone(), depth)]),
                status: HpoTrialStatus::Completed,
                score: self.score,
                rung: 0,
                duration: 0.0,
                intermediates: self.intermediates.clone(),
                failure: None,
            },
        }])
    }
    fn checkpoint(&self) -> Result<HpoCheckpointArtifact> {
        Ok(HpoCheckpointArtifact {
            schema_version: HPO_CHECKPOINT_SCHEMA_VERSION,
            artifact_kind: "optimizer_state".into(),
            format: "depth-stub".into(),
            abi_major: 1,
            abi_min_minor: 0,
            binding: HpoStudyBinding {
                controller_id: self.study.controller_id.clone(),
                study_id: self.study.study_id.clone(),
                search_space_fingerprint: self.study.search_space.fingerprint().unwrap(),
                optimizer_fingerprint: self.study.optimizer.fingerprint().unwrap(),
            },
            backend_abi: self.study.backend_abi.clone(),
            opaque_payload: vec![6],
            payload_sha256: format!("{:x}", Sha256::digest([6])),
        })
    }
}
