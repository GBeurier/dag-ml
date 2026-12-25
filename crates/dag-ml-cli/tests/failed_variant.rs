//! A persistent process adapter says that an operator failed.

use std::path::Path;
use std::process::Command;

/// `expected` is the error of the variant that failed.
fn check(environment: &str, expected: &str) {
    let output = format!("dagml-failed-variant-{environment}-{}", std::process::id());
    let output = std::env::temp_dir().join(output);
    let run = Command::new(env!("CARGO_BIN_EXE_dag-ml-cli"))
        .env(environment, "1")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .args([
            "run-process-cv-refit-bundle",
            "--graph",
            "examples/minimal_graph.json",
            "--campaign",
            "examples/campaign_oof_generation_param_overrides.json",
            "--controllers",
            "examples/controller_manifests.json",
            "--envelope",
            "examples/fixtures/data/coordinator_data_plan_envelope_sample1234.json",
            "--adapter",
            "crates/dag-ml-cli/tests/fixtures/failing_variant/adapter.py",
            "--persistent",
            "--bundle-id",
            "bundle:failed.variant",
            "--plan-id",
            "plan:failed.variant",
            "--run-id",
            "run:failed.variant",
            "--output",
        ])
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bundle = std::fs::read_to_string(&output).unwrap();
    std::fs::remove_file(&output).unwrap();
    let bundle: serde_json::Value = serde_json::from_str(&bundle).unwrap();
    let failed = bundle["scores"]["failed_variants"].as_array().unwrap();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["error"], expected);
    assert_eq!(failed[0]["choices"]["model_family"]["label"], "rf");
    assert_ne!(bundle["selected_variant_id"], failed[0]["variant_id"]);
    // The bundle has no time: two equal runs give the same bytes.
    let records = bundle["metadata"]["variant_records"].as_array().unwrap();
    assert_eq!(records.len(), 2);
    for record in records {
        let failed_one = record["variant_id"] == failed[0]["variant_id"];
        assert_eq!(
            record["status"],
            if failed_one { "failed" } else { "scored" }
        );
        assert!(record["choices"][0]["params"].is_object());
        assert!(record.get("elapsed_ns").is_none());
    }
    let warnings = bundle["metadata"]["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 1);
    let warning = warnings[0].as_str().unwrap();
    assert!(
        warning.starts_with("1 of 2 variants failed and is not in the comparison: ")
            && warning.ends_with(&format!(
                " ({expected}). The best variant is chosen among the 1 that worked."
            )),
        "{warning}"
    );
}

#[test]
fn a_bundle_records_the_variant_that_failed_in_the_adapter() {
    check("RAISES", "ValueError: no trees, fold 1");
}

#[test]
fn a_bundle_records_the_variant_with_a_null_prediction() {
    check(
        "NOT_FINITE",
        "non-finite predictions in 1 of 2 rows, fold 1",
    );
}
