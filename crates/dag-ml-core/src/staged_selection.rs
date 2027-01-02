//! Ranked screen and exact-rescore orchestration over an authoritative FoldSet.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::campaign::stable_json_fingerprint;
use crate::error::{DagMlError, Result};
use crate::fold::{fold_set_fingerprint, FoldPartitionMode, FoldSet};
use crate::nested_selection::{retain_ranked_candidate_ids, CandidateRetentionGroup};
use crate::runtime::{HandleKind, HandleRef};
use crate::Shared;

pub const STAGED_SELECTION_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagedCandidate {
    pub id: String,
    /// Quota category, for example the head of a chain.
    pub group: String,
    /// Canonical candidate semantics. Scoring policy and batch location belong to the stage.
    pub params: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateScreen {
    pub id: String,
    /// Declared order resolves equal stage scores.
    pub candidates: Vec<String>,
    pub batch_size: usize,
    pub top_k: usize,
    #[serde(default)]
    pub per_group_top_k: Option<usize>,
    /// Policy supplied to the scoring controller, for example an exact or proxy route.
    pub policy: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagedSelectionRequest {
    pub schema_version: u32,
    pub fold_set: Shared<FoldSet>,
    pub bank: Vec<StagedCandidate>,
    pub screens: Vec<CandidateScreen>,
    pub refit_top_k: usize,
    #[serde(default)]
    pub refit_per_group_top_k: Option<usize>,
    pub exact_batch_size: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagedScore {
    pub candidate_id: String,
    /// Lower is better. The exact pass compares a single loss on the complete calibration CV.
    pub loss: f64,
}

/// All callbacks operate on the declared calibration population.
/// Stage policy cannot replace the FoldSet or its fingerprint.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum StagedSelectionTask<'a> {
    Plan {
        fold_set: &'a FoldSet,
        fold_set_fingerprint: &'a str,
    },
    Screen {
        fold_set_fingerprint: &'a str,
        stage_id: &'a str,
        policy: &'a BTreeMap<String, Value>,
        candidates: Vec<&'a StagedCandidate>,
    },
    ExactScore {
        fold_set_fingerprint: &'a str,
        candidates: Vec<&'a StagedCandidate>,
    },
    Refit {
        fold_set_fingerprint: &'a str,
        candidate: &'a StagedCandidate,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum StagedSelectionResult {
    Ready {
        fold_set_fingerprint: String,
    },
    Scores {
        fold_set_fingerprint: String,
        scores: Vec<StagedScore>,
    },
    Fitted {
        fold_set_fingerprint: String,
        candidate_id: String,
        model: HandleRef,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagedSelectionOutcome {
    pub schema_version: u32,
    pub fold_set_fingerprint: String,
    /// Each stage retains an independent global and per-group list.
    pub screens: Vec<ScreenRetention>,
    /// Union in first-retained order (global, then groups in lexical order).
    pub exact_scores: Vec<StagedScore>,
    pub winner: StagedScore,
    pub model: HandleRef,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenRetention {
    pub stage_id: String,
    pub global: Vec<StagedScore>,
    pub groups: BTreeMap<String, Vec<StagedScore>>,
}

fn invalid(message: impl Into<String>) -> DagMlError {
    DagMlError::CampaignValidation(format!("staged selection: {}", message.into()))
}

fn validate_request(request: &StagedSelectionRequest) -> Result<BTreeMap<&str, &StagedCandidate>> {
    if request.schema_version != STAGED_SELECTION_SCHEMA_VERSION {
        return Err(invalid("unsupported schema version"));
    }
    request.fold_set.validate()?;
    // This profile can express one validation fold per calibration row.
    // It cannot express a per-fold train subset other than its complement.
    if request.fold_set.folds.len() < 2
        || request.fold_set.partition_mode != FoldPartitionMode::Partition
        || request.fold_set.folds.iter().any(|fold| {
            fold.train_sample_ids.is_empty()
                || fold.train_sample_ids.len() + fold.validation_sample_ids.len()
                    != request.fold_set.sample_ids.len()
        })
    {
        return Err(invalid(
            "expected a complete calibration CV partition with complementary training folds",
        ));
    }
    if request.bank.is_empty()
        || request.screens.is_empty()
        || request.exact_batch_size == 0
        || request.refit_top_k == 0
        || request.refit_per_group_top_k == Some(0)
    {
        return Err(invalid(
            "candidate bank, screens and positive ranking budgets are required",
        ));
    }

    let mut bank = BTreeMap::new();
    let mut signatures = BTreeSet::new();
    for candidate in &request.bank {
        if candidate.id.trim().is_empty()
            || candidate.group.trim().is_empty()
            || bank.insert(candidate.id.as_str(), candidate).is_some()
            || !signatures.insert(stable_json_fingerprint(&(
                &candidate.group,
                &candidate.params,
            ))?)
        {
            return Err(invalid(
                "candidate IDs and semantic descriptors must be unique and nonempty",
            ));
        }
    }
    let mut stages = BTreeSet::new();
    for screen in &request.screens {
        let ids = screen.candidates.iter().collect::<BTreeSet<_>>();
        if screen.id.trim().is_empty()
            || !stages.insert(&screen.id)
            || ids.is_empty()
            || ids.len() != screen.candidates.len()
            || ids.iter().any(|id| !bank.contains_key(id.as_str()))
            || screen.batch_size == 0
            || screen.top_k == 0
            || screen.per_group_top_k == Some(0)
        {
            return Err(invalid(format!(
                "invalid candidates or budgets in stage `{}`",
                screen.id
            )));
        }
    }
    Ok(bank)
}

fn validated_scores(
    result: StagedSelectionResult,
    scope: &str,
    candidates: &[String],
) -> Result<Vec<StagedScore>> {
    let StagedSelectionResult::Scores {
        fold_set_fingerprint,
        scores,
    } = result
    else {
        return Err(invalid("scoring did not return candidate observations"));
    };
    if scope != fold_set_fingerprint || scores.len() != candidates.len() {
        return Err(invalid(
            "score response differs from the requested calibration scope or candidate count",
        ));
    }
    let mut by_id = BTreeMap::new();
    for row in scores {
        if !row.loss.is_finite()
            || row.loss < 0.0
            || by_id.insert(row.candidate_id.clone(), row).is_some()
        {
            return Err(invalid(
                "score response contains duplicate IDs or an invalid loss",
            ));
        }
    }
    candidates
        .iter()
        .map(|id| {
            by_id
                .remove(id)
                .ok_or_else(|| invalid(format!("missing score for `{id}`")))
        })
        .collect()
}

fn merge_screen_lists<'a>(lists: impl Iterator<Item = &'a [StagedScore]>) -> Vec<&'a str> {
    let mut merged: Vec<&StagedScore> = Vec::new();
    let mut index = BTreeMap::new();
    for row in lists.flatten() {
        let entry = index.entry(row.candidate_id.as_str());
        match entry {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(merged.len());
                merged.push(row);
            }
            std::collections::btree_map::Entry::Occupied(slot) => {
                let current = &mut merged[*slot.get()];
                if row.loss < current.loss {
                    *current = row;
                }
            }
        }
    }
    merged.sort_by(|left, right| {
        left.loss
            .partial_cmp(&right.loss)
            .expect("validated scores")
    });
    merged
        .into_iter()
        .map(|row| row.candidate_id.as_str())
        .collect()
}

/// Score each stage, retain ranked quotas, exact-score their deduplicated union,
/// and refit the lowest exact loss. Ties in the exact pass use retained order.
/// The controller receives no evaluation handle or held-out target.
pub fn execute_staged_selection(
    request: &StagedSelectionRequest,
    mut invoke: impl FnMut(StagedSelectionTask<'_>) -> Result<StagedSelectionResult>,
) -> Result<StagedSelectionOutcome> {
    let bank = validate_request(request)?;
    let fold_set = &request.fold_set;
    let scope = fold_set_fingerprint(fold_set)?;
    let ready = invoke(StagedSelectionTask::Plan {
        fold_set,
        fold_set_fingerprint: &scope,
    })?;
    if ready
        != (StagedSelectionResult::Ready {
            fold_set_fingerprint: scope.clone(),
        })
    {
        return Err(invalid(
            "controller did not acknowledge the calibration scope",
        ));
    }
    let mut screens = Vec::with_capacity(request.screens.len());

    for stage in &request.screens {
        let mut ranked = Vec::with_capacity(stage.candidates.len());
        for ids in stage.candidates.chunks(stage.batch_size) {
            let scored = invoke(StagedSelectionTask::Screen {
                fold_set_fingerprint: &scope,
                stage_id: &stage.id,
                policy: &stage.policy,
                candidates: ids.iter().map(|id| bank[id.as_str()]).collect(),
            })?;
            ranked.extend(validated_scores(scored, &scope, ids)?);
        }
        ranked.sort_by(|left, right| {
            left.loss
                .partial_cmp(&right.loss)
                .expect("validated scores")
        });
        let mut groups: BTreeMap<String, Vec<StagedScore>> = BTreeMap::new();
        if let Some(limit) = stage.per_group_top_k {
            for row in &ranked {
                let list = groups
                    .entry(bank[row.candidate_id.as_str()].group.clone())
                    .or_default();
                if list.len() < limit {
                    list.push(row.clone());
                }
            }
        }
        ranked.truncate(stage.top_k);
        screens.push(ScreenRetention {
            stage_id: stage.id.clone(),
            global: ranked,
            groups,
        });
    }

    let global = merge_screen_lists(screens.iter().map(|screen| screen.global.as_slice()));
    let categories = screens
        .iter()
        .flat_map(|screen| screen.groups.keys())
        .collect::<BTreeSet<_>>();
    let groups = categories
        .into_iter()
        .map(|group| {
            merge_screen_lists(
                screens
                    .iter()
                    .filter_map(|screen| screen.groups.get(group).map(Vec::as_slice)),
            )
        })
        .collect::<Vec<_>>();
    let mut quotas = vec![CandidateRetentionGroup {
        ranked_ids: &global,
        limit: request.refit_top_k,
    }];
    if let Some(limit) = request.refit_per_group_top_k {
        quotas.extend(groups.iter().map(|ids| CandidateRetentionGroup {
            ranked_ids: ids,
            limit,
        }));
    }

    let retained = retain_ranked_candidate_ids(&quotas)?
        .candidate_ids
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let mut exact_scores = Vec::with_capacity(retained.len());
    for ids in retained.chunks(request.exact_batch_size) {
        let scored = invoke(StagedSelectionTask::ExactScore {
            fold_set_fingerprint: &scope,
            candidates: ids.iter().map(|id| bank[id.as_str()]).collect(),
        })?;
        exact_scores.extend(validated_scores(scored, &scope, ids)?);
    }
    let winner = exact_scores
        .iter()
        .min_by(|left, right| {
            left.loss
                .partial_cmp(&right.loss)
                .expect("validated scores")
        })
        .cloned()
        .ok_or_else(|| invalid("no candidate survived screening"))?;
    let fitted = invoke(StagedSelectionTask::Refit {
        fold_set_fingerprint: &scope,
        candidate: bank[winner.candidate_id.as_str()],
    })?;
    let StagedSelectionResult::Fitted {
        fold_set_fingerprint,
        candidate_id,
        model,
    } = fitted
    else {
        return Err(invalid("refit did not return a fitted model handle"));
    };
    if fold_set_fingerprint != scope
        || candidate_id != winner.candidate_id
        || model.kind != HandleKind::Model
        || model.handle == 0
    {
        return Err(invalid(
            "refit returned an unmatched scope, candidate or model handle",
        ));
    }
    Ok(StagedSelectionOutcome {
        schema_version: STAGED_SELECTION_SCHEMA_VERSION,
        fold_set_fingerprint: scope,
        screens,
        exact_scores,
        winner,
        model,
    })
}

/// Decode only the coordinator request. Hosts lower domain recipes before dispatch.
pub fn parse_staged_selection_request(payload: &str) -> crate::Result<StagedSelectionRequest> {
    crate::deserialize_external_contract(
        payload,
        "staged selection request",
        crate::DagMlError::CampaignValidation,
    )
}
