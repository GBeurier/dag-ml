//! Controller for exercising native studies without a backend.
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
        // Trial 2 repeats the depth of trial 1 and trial 3 has another one.
        let proposals = (1..=i64::from(context.trial_budget_total))
            .zip([6, 6, 4])
            .map(|(trial_id, depth)| {
                let mut variant = context.base_variant.clone();
                variant.choices.insert(
                    "native_hpo".into(),
                    GenerationChoice {
                        label: format!("trial:{trial_id}"),
                        value: json!({"trial_id": trial_id}),
                        param_overrides: vec![GenerationParamOverride {
                            node_id: context.target_node_id.clone(),
                            params: BTreeMap::from([(
                                context.parameter_paths["depth"].clone(),
                                json!(depth),
                            )]),
                        }],
                        active_subsequence: None,
                    },
                );
                let base = &context.base_variant.fingerprint;
                let choices = &variant.choices;
                let (id, fingerprint) = match &context.proposal_namespace {
                    Some(namespace) => (
                        format!("hpo:scope:{namespace}:trial:{trial_id}"),
                        stable_json_fingerprint(&(base, namespace, choices, trial_id))?,
                    ),
                    None => (
                        format!("hpo:trial:{trial_id}"),
                        stable_json_fingerprint(&(base, choices, trial_id))?,
                    ),
                };
                variant.variant_id = VariantId::new(id)?;
                variant.fingerprint = fingerprint;
                Ok((depth, RuntimeHpoProposal { trial_id, variant }))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Box::new(DepthSession {
            proposals,
            study: context.study.clone(),
            asked: 0,
            scores: vec![],
            intermediates: BTreeMap::new(),
        }))
    }
}

struct DepthSession {
    proposals: Vec<(i64, RuntimeHpoProposal)>,
    study: HpoStudyConfig,
    asked: usize,
    scores: Vec<f64>,
    intermediates: BTreeMap<i64, Vec<HpoIntermediate>>,
}

impl RuntimeTunerSession for DepthSession {
    fn trial_history_len(&self) -> Result<u32> {
        Ok(self.asked as u32)
    }
    fn ask(&mut self) -> Result<Option<RuntimeHpoProposal>> {
        let proposal = self.proposals.get(self.asked).map(|(_, p)| p.clone());
        self.asked += usize::from(proposal.is_some());
        Ok(proposal)
    }
    fn report_intermediate(
        &mut self,
        report: RuntimeHpoIntermediate,
    ) -> Result<RuntimeHpoIntermediateOutcome> {
        let reports = self.intermediates.entry(report.trial_id).or_default();
        reports.push(HpoIntermediate {
            sequence: reports.len() as i64 + 1,
            step: report.step,
            score: report.score,
            should_prune: false,
        });
        Ok(RuntimeHpoIntermediateOutcome::Continue)
    }
    fn tell(&mut self, id: i64, terminal: RuntimeHpoTerminal) -> Result<()> {
        assert_eq!(id, self.scores.len() as i64 + 1);
        let RuntimeHpoTerminal::Completed { score } = terminal else {
            panic!("{terminal:?}")
        };
        self.scores.push(score);
        Ok(())
    }
    /// The earliest best trial, like the optimizer of Methods.
    fn incumbent(
        &self,
        variants: &BTreeMap<i64, VariantId>,
    ) -> Result<Option<RuntimeHpoIncumbent>> {
        let best = (0..self.scores.len())
            .min_by(|a, b| self.scores[*a].total_cmp(&self.scores[*b]))
            .unwrap();
        let trial_id = best as i64 + 1;
        Ok(Some(RuntimeHpoIncumbent {
            trial_id,
            variant_id: variants[&trial_id].clone(),
            score: self.scores[best],
            metric: "rmse".into(),
            direction: HpoDirection::Minimize,
        }))
    }
    fn terminal_trial_snapshots(
        &self,
        variants: &BTreeMap<i64, VariantId>,
    ) -> Result<Vec<RuntimeHpoTerminalSnapshot>> {
        let snapshot = |((value, proposal), score): (&(i64, RuntimeHpoProposal), &f64)| {
            let id = proposal.trial_id;
            let depth = HpoTrialParameter {
                name: "depth".into(),
                value: *value as f64,
                native_kind: Some(HpoNativeParameterKind::Int),
                active: true,
                integer: true,
                category_type: None,
                category_index: None,
                category_label: None,
            };
            RuntimeHpoTerminalSnapshot {
                variant_id: Some(variants[&id].clone()),
                trial: HpoTrial {
                    id,
                    ask_sequence: id,
                    terminal_sequence: Some(id),
                    parameter_order: vec![depth.name.clone()],
                    parameters: BTreeMap::from([(depth.name.clone(), depth)]),
                    status: HpoTrialStatus::Completed,
                    score: Some(*score),
                    rung: 0,
                    duration: 0.0,
                    intermediates: self.intermediates.get(&id).cloned().unwrap_or_default(),
                    failure: None,
                },
            }
        };
        Ok(self
            .proposals
            .iter()
            .zip(&self.scores)
            .map(snapshot)
            .collect())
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
