use dag_ml_core::{
    execute_staged_selection, ControllerId, HandleKind, HandleRef, StagedScore,
    StagedSelectionRequest, StagedSelectionResult, StagedSelectionTask,
};
use serde_json::json;

fn request() -> StagedSelectionRequest {
    serde_json::from_value(json!({
        "schema_version": 1,
        "fold_set": {
            "id": "staged-calibration",
            "sample_ids": ["sample:a", "sample:b"],
            "folds": [
                {"fold_id": "fold:0", "train_sample_ids": ["sample:b"], "validation_sample_ids": ["sample:a"]},
                {"fold_id": "fold:1", "train_sample_ids": ["sample:a"], "validation_sample_ids": ["sample:b"]}
            ],
            "target_missing_sample_ids": ["sample:missing"]
        },
        "bank": [
            {"id": "r0", "group": "ridge", "params": {"parameter": 0.125}},
            {"id": "r1", "group": "ridge", "params": {"parameter": 1}},
            {"id": "p0", "group": "pls", "params": {"parameter": 1}},
            {"id": "p1", "group": "pls", "params": {"parameter": 2}}
        ],
        "screens": [
            {"id": "a", "candidates": ["r0", "r1", "p0"], "batch_size": 2, "top_k": 2, "per_group_top_k": 1, "policy": {}},
            {"id": "b", "candidates": ["r0", "p1", "p0"], "batch_size": 2, "top_k": 2, "per_group_top_k": 1, "policy": {}}
        ],
        "refit_top_k": 1, "refit_per_group_top_k": 1, "exact_batch_size": 4
    }))
    .unwrap()
}

#[test]
fn quota_union_excludes_duplicates_and_refits_only_the_exact_winner() {
    let (mut screen_calls, mut exact_calls, mut refit_calls) = (0, 0, 0);
    let result = execute_staged_selection(&request(), |task| match task {
        StagedSelectionTask::Plan {
            fold_set,
            fold_set_fingerprint,
        } => {
            assert_eq!(fold_set.sample_ids.len(), 2);
            Ok(StagedSelectionResult::Ready {
                fold_set_fingerprint: fold_set_fingerprint.into(),
            })
        }
        StagedSelectionTask::Screen {
            fold_set_fingerprint,
            stage_id,
            candidates,
            ..
        } => {
            screen_calls += 1;
            assert!(candidates.len() <= 2);
            Ok(StagedSelectionResult::Scores {
                fold_set_fingerprint: fold_set_fingerprint.into(),
                scores: candidates
                    .iter()
                    .rev()
                    .map(|candidate| StagedScore {
                        candidate_id: candidate.id.clone(),
                        loss: match (stage_id, candidate.id.as_str()) {
                            ("a", "r0") => 1.0,
                            ("a", "r1") => 2.0,
                            ("a", "p0") => 3.0,
                            ("b", "r0") => 0.7,
                            ("b", "p1") => 0.5,
                            ("b", "p0") => 0.8,
                            other => panic!("unexpected candidate {other:?}"),
                        },
                    })
                    .collect(),
            })
        }
        StagedSelectionTask::ExactScore {
            fold_set_fingerprint,
            candidates,
        } => {
            exact_calls += 1;
            assert_eq!(
                candidates
                    .iter()
                    .map(|candidate| candidate.id.as_str())
                    .collect::<Vec<_>>(),
                ["p1", "r0"]
            );
            Ok(StagedSelectionResult::Scores {
                fold_set_fingerprint: fold_set_fingerprint.into(),
                scores: candidates
                    .iter()
                    .rev()
                    .map(|candidate| StagedScore {
                        candidate_id: candidate.id.clone(),
                        loss: if candidate.id == "r0" { 0.1 } else { 0.2 },
                    })
                    .collect(),
            })
        }
        StagedSelectionTask::Refit {
            fold_set_fingerprint,
            candidate,
        } => {
            refit_calls += 1;
            assert_eq!(candidate.id, "r0");
            Ok(StagedSelectionResult::Fitted {
                fold_set_fingerprint: fold_set_fingerprint.into(),
                candidate_id: candidate.id.clone(),
                model: HandleRef {
                    handle: 1,
                    kind: HandleKind::Model,
                    owner_controller: ControllerId::new("controller:fixture").unwrap(),
                },
            })
        }
    })
    .unwrap();
    assert_eq!((screen_calls, exact_calls, refit_calls), (4, 1, 1));
    assert_eq!(result.winner.candidate_id, "r0");
    assert_eq!(result.screens[0].groups["pls"][0].candidate_id, "p0");
}

#[test]
fn refuses_incomplete_training_complements_before_the_host_callback() {
    let mut broken = request();
    broken.fold_set.folds[0].train_sample_ids.clear();
    let error =
        execute_staged_selection(&broken, |_| panic!("invalid fold reached the host")).unwrap_err();
    assert!(error.to_string().contains("complementary training"));
}

#[test]
fn refuses_a_score_returned_for_a_different_calibration_scope() {
    let error = execute_staged_selection(&request(), |task| match task {
        StagedSelectionTask::Plan {
            fold_set_fingerprint,
            ..
        } => Ok(StagedSelectionResult::Ready {
            fold_set_fingerprint: fold_set_fingerprint.into(),
        }),
        StagedSelectionTask::Screen { .. } => Ok(StagedSelectionResult::Scores {
            fold_set_fingerprint: "wrong-scope".into(),
            scores: Vec::new(),
        }),
        _ => panic!("unmatched score reached exact selection"),
    })
    .unwrap_err();
    assert!(error.to_string().contains("requested calibration scope"));
}

fn aom_recipe() -> serde_json::Value {
    json!({
        "schema_version": 1,
        "method_id": "aom_pop.aom_staged_chain_campaign",
        "fold_set": request().fold_set,
        "chains": {
            "identity": [[0, []]],
            "difference": [[7, [1.0]], [15, [1.0]]]
        },
        "stages": [
            {
                "id": "proxy", "chain_ids": ["identity", "difference"], "ridge_lambdas": [0.125],
                "pls_components": [1], "top_k": 2, "per_head_top_k": 2, "batch_size": 5,
                "pls_score_mode": "gcv_proxy"
            },
            {
                "id": "exact", "chain_ids": ["difference"], "ridge_lambdas": [0.125, 1.0],
                "top_k": 1, "per_head_top_k": 1, "batch_size": 3, "moment_policy": "materialized"
            }
        ],
        "fit": {
            "center_x": true, "scale_x": true, "center_y": true, "scale_y": false,
            "moment_policy": "force"
        },
        "refit_top_k": 2, "refit_per_head_top_k": 1, "exact_batch_size": 4
    })
}

#[test]
fn public_aom_recipe_reuses_ids_and_preserves_screen_and_exact_settings() {
    let source = aom_recipe().to_string();
    let request = dag_ml_core::parse_staged_selection_request(&source).unwrap();
    assert_eq!(request.bank.len(), 5);
    assert_eq!(request.fold_set, self::request().fold_set);
    assert_eq!(request.screens[0].policy["pls_score_mode"], "gcv_proxy");
    assert_eq!(request.screens[1].policy["moment_policy"], "materialized");
    assert_eq!(request.screens[0].per_group_top_k, Some(2));
    assert_eq!(request.screens[1].per_group_top_k, Some(1));
    assert_eq!(request.screens[0].candidates[2], "difference.ridge.0.125");
    assert_eq!(request.screens[1].candidates[0], "difference.ridge.0.125");
    assert_eq!(
        request.bank[2].params["chain"],
        json!([[7, [1.0]], [15, [1.0]]])
    );
    assert_eq!(request.bank[2].params["fit"]["scale_x"], true);
    assert_eq!(request.bank[2].params["fit"]["moment_policy"], "force");
}

#[test]
fn public_aom_alias_refuses_wrong_stage_count_and_unsupported_options() {
    let mut recipe = aom_recipe();
    recipe["method_id"] = json!("aom_pop.aom_chain_screen_refit");
    assert!(dag_ml_core::parse_staged_selection_request(&recipe.to_string()).is_err());
    recipe["stages"].as_array_mut().unwrap().pop();
    assert!(dag_ml_core::parse_staged_selection_request(&recipe.to_string()).is_ok());
    recipe["checkpoint_path"] = json!("checkpoint.json");
    assert!(dag_ml_core::parse_staged_selection_request(&recipe.to_string()).is_err());
}
