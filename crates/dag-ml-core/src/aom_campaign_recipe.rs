//! Declarative Methods AOM campaign lowering over ranked staged selection.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::canonical::deserialize_external_contract;
use crate::error::{DagMlError, Result};
use crate::fold::FoldSet;
use crate::staged_selection::{CandidateScreen, StagedCandidate, StagedSelectionRequest};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AomCampaignMethod {
    #[serde(rename = "aom_pop.aom_chain_screen_refit")]
    ScreenRefit,
    #[serde(rename = "aom_pop.aom_staged_chain_campaign")]
    StagedCampaign,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AomMomentPolicy {
    #[default]
    Auto,
    Materialized,
    Force,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AomScreenScore {
    #[default]
    Cv,
    GcvProxy,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AomFitSettings {
    pub center_x: bool,
    pub scale_x: bool,
    pub center_y: bool,
    pub scale_y: bool,
    #[serde(default)]
    pub moment_policy: AomMomentPolicy,
}

/// One strict Methods chain descriptor, in native operator order. Methods
/// validates each operator kind and parameter arity against its own manifest.
pub type AomChain = Vec<(i32, Vec<f64>)>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AomCampaignStage {
    pub id: String,
    pub chain_ids: Vec<String>,
    #[serde(default)]
    pub ridge_lambdas: Vec<f64>,
    #[serde(default)]
    pub pls_components: Vec<i32>,
    pub batch_size: usize,
    pub top_k: usize,
    #[serde(default)]
    pub per_head_top_k: Option<usize>,
    #[serde(default)]
    pub pls_score_mode: AomScreenScore,
    #[serde(default)]
    pub moment_policy: AomMomentPolicy,
}

/// Explicit portable profile of the original AOM operations.
///
/// No data, fitted states or floating-point scores are needed to lower this
/// recipe. Only the Methods controller can validate or execute its operators.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AomCampaignRecipe {
    pub schema_version: u32,
    pub method_id: AomCampaignMethod,
    pub fold_set: FoldSet,
    pub chains: BTreeMap<String, AomChain>,
    pub stages: Vec<AomCampaignStage>,
    pub fit: AomFitSettings,
    pub refit_top_k: usize,
    #[serde(default)]
    pub refit_per_head_top_k: Option<usize>,
    pub exact_batch_size: usize,
}

fn invalid(message: impl Into<String>) -> DagMlError {
    DagMlError::CampaignValidation(format!("AOM campaign recipe: {}", message.into()))
}

impl AomCampaignRecipe {
    /// Expand the explicit chain and head grids into the existing staged
    /// request. An overlapping chain/head/parameter is one candidate across
    /// stages. First declaration supplies its stable ordinal order.
    pub fn lower(self) -> Result<StagedSelectionRequest> {
        if self.schema_version != 1
            || self.stages.is_empty()
            || (self.method_id == AomCampaignMethod::ScreenRefit && self.stages.len() != 1)
        {
            return Err(invalid("expected recipe v1 and the alias's stage count"));
        }
        let mut chain_semantics = BTreeSet::new();
        for (id, chain) in &self.chains {
            if id.is_empty()
                || !id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
                || chain.is_empty()
                || chain.iter().any(|(kind, params)| {
                    *kind < 0 || params.iter().any(|param| !param.is_finite())
                })
                || !chain_semantics.insert(serde_json::to_string(chain)?)
            {
                return Err(invalid(format!("invalid or duplicate chain {id:?}")));
            }
        }
        let mut bank = Vec::new();
        let mut candidate_ids = BTreeSet::new();
        let mut screens = Vec::with_capacity(self.stages.len());
        let fit = serde_json::to_value(self.fit)?;
        for stage in self.stages {
            if stage
                .ridge_lambdas
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
                || stage.pls_components.iter().any(|value| *value < 1)
            {
                return Err(invalid(format!(
                    "invalid head grid in stage {:?}",
                    stage.id
                )));
            }
            let mut ids = Vec::new();
            for chain_id in &stage.chain_ids {
                let chain = self
                    .chains
                    .get(chain_id)
                    .ok_or_else(|| invalid(format!("undeclared chain {chain_id:?}")))?;
                for (head, parameter) in stage
                    .ridge_lambdas
                    .iter()
                    .map(|&value| ("ridge", json!(value.abs())))
                    .chain(
                        stage
                            .pls_components
                            .iter()
                            .map(|value| ("pls", json!(value))),
                    )
                {
                    let id = format!("{chain_id}.{head}.{parameter}");
                    if candidate_ids.insert(id.clone()) {
                        bank.push(StagedCandidate {
                            id: id.clone(),
                            group: head.into(),
                            params: BTreeMap::from([
                                ("chain".into(), serde_json::to_value(chain)?),
                                ("parameter".into(), parameter),
                                ("fit".into(), fit.clone()),
                            ]),
                        });
                    }
                    ids.push(id);
                }
            }
            screens.push(CandidateScreen {
                id: stage.id,
                candidates: ids,
                batch_size: stage.batch_size,
                top_k: stage.top_k,
                per_group_top_k: stage.per_head_top_k,
                policy: BTreeMap::from([
                    ("pls_score_mode".into(), json!(stage.pls_score_mode)),
                    ("moment_policy".into(), json!(stage.moment_policy)),
                ]),
            });
        }
        Ok(StagedSelectionRequest {
            schema_version: 1,
            fold_set: self.fold_set,
            bank,
            screens,
            refit_top_k: self.refit_top_k,
            refit_per_group_top_k: self.refit_per_head_top_k,
            exact_batch_size: self.exact_batch_size,
        })
    }
}

/// Read either a generic staged request or one of the explicit AOM recipes.
/// Both forms use the same staged coordinator and callback operations.
pub fn parse_staged_selection_request(payload: &str) -> Result<StagedSelectionRequest> {
    #[derive(Deserialize)]
    struct RequestRoute {
        method_id: Option<AomCampaignMethod>,
    }
    let route: RequestRoute = serde_json::from_str(payload)?;
    if route.method_id.is_some() {
        let recipe: AomCampaignRecipe =
            deserialize_external_contract(payload, "AOM campaign recipe", invalid)?;
        recipe.lower()
    } else {
        deserialize_external_contract(
            payload,
            "staged selection request",
            DagMlError::CampaignValidation,
        )
    }
}
