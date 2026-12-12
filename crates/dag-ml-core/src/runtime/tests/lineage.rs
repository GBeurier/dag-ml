use super::*;

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn lineage_rejects_duplicate_or_out_of_scope_early_stopping_records() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../examples/fixtures/criteria/criteria_contracts.v1.json"
    ))
    .unwrap();
    let record =
        EarlyStoppingRecord::from_json(&fixture["valid"]["early_stopping_record"].to_string())
            .unwrap();
    let mut lineage = LineageRecord {
        record_id: LineageId::new("lineage:early-stopping").unwrap(),
        run_id: RunId::new("run:early-stopping").unwrap(),
        node_id: record.node_id.clone(),
        phase: record.phase,
        controller_id: ControllerId::new("controller:early-stopping").unwrap(),
        controller_version: "1.0.0".to_string(),
        variant_id: None,
        fold_id: record.fold_id.clone(),
        branch_path: Vec::new(),
        input_lineage: Vec::new(),
        artifact_refs: Vec::new(),
        params_fingerprint: "params:early-stopping".to_string(),
        data_model_shape_fingerprint: None,
        aggregation_policy_fingerprint: None,
        seed: Some(42),
        unsafe_flags: BTreeSet::new(),
        metrics: BTreeMap::new(),
        loss_attestations: Vec::new(),
        early_stopping_records: vec![record.clone()],
        fit_observation: None,
        target_domain: None,
    };
    lineage.validate().unwrap();

    lineage.early_stopping_records.push(record.clone());
    assert!(lineage
        .validate()
        .unwrap_err()
        .to_string()
        .contains("duplicate early-stopping role"));

    lineage.early_stopping_records = vec![record];
    lineage.node_id = NodeId::new("model:other").unwrap();
    assert!(lineage
        .validate()
        .unwrap_err()
        .to_string()
        .contains("does not match lineage task scope"));
}

#[test]
fn residual_gate_bundle_records_restore_one_portable_refit_scope() {
    let mut ctx = RunContext::new(RunId::new("run:residual.gate.replay").unwrap(), Some(17));
    let records = serde_json::json!([{
        "variant_id": "variant:base", "fold_id": null, "gate": 0.625, "rli": 0.18
    }]);
    ctx.import_residual_gate_records(&records).unwrap();
    assert_eq!(ctx.residual_gate_records()[0].gate, 0.625);
    ctx.import_residual_gate_records(&records).unwrap();
    assert_eq!(ctx.residual_gate_records().len(), 1);
    let tampered = serde_json::json!([{
        "variant_id": "variant:base", "fold_id": null, "gate": 0.75, "rli": 0.18
    }]);
    assert!(ctx.import_residual_gate_records(&tampered).is_err());
    let invalid = serde_json::json!([{
        "variant_id": "variant:base", "fold_id": null, "gate": 1.1, "rli": 0.18
    }]);
    assert!(ctx.import_residual_gate_records(&invalid).is_err());
}
