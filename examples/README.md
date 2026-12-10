# Examples

These fixtures are part of the public integration surface. Keep them small,
deterministic, and runnable from the commands documented in [generated examples](generated/README.md).

| Audience | Start here | Purpose |
|---|---|---|
| Pipeline author | `pipeline_dsl_nirs4all_compat.json` | Compile the nirs4all-compatible JSON profile without importing nirs4all. |
| Host-controller author | `adapters/python_process_controller.py` and `controller_manifests.json` | Exercise process-controller handshakes, manifests, task input, and result validation. |
| Methods diagnostics host | `adapters/methods_procedure_python_controller.py` | Run terminal Methods generic procedures on a model data port in an initial full refit, archive results-only records, reproduce them by cold re-fit, and replay the full package fit-free. The qualification needs a pinned `libn4m`; see [terminal procedures](../docs/contracts/initial-full-refit-v1.md#terminal-procedures). |
| Methods raw-input diagnostics | `adapters/methods_procedure_python_controller.py` | Run a terminal Methods procedure on the raw named input of a `chart` step, with no model or fit, on archived `.n4a` qualification cases. Checks fit-free packages, results-only cold re-fits, PREDICT replay and capability refusals; see [model-free procedures](../docs/contracts/initial-full-refit-v1.md#model-free-procedures-on-raw-input). |
| Methods reference-role diagnostics | `adapters/methods_procedure_python_controller.py` | Bind an explicit reference population (`target_domain`, Methods `X_target`) to a `chart` procedure on a second raw input, on archived `.n4a` LOF novelty, PCA reference QC and spectral reference QC cases. Checks the recorded reference rows, a cold re-fit, PREDICT against the fixed reference on two cohorts, and swap, ID, missing and pooling refusals. |
| R and Octave raw-input diagnostics | `adapters/octave_methods_roles_adapter.m`, `adapters/r_methods_multimodal_adapter.R` (typed results from the Methods R package's `n4m_run_typed`) | The same model-free procedures in R and Octave host processes over the JSONL process frames: a `chart` manifest selects each adapter's procedure profile. The qualification reruns the archived Python raw-input bundles and requires the same typed `result_fingerprint` and `input_data_identities`, a results-only cold re-execution in a fresh process, a fit-free PREDICT replay and host refusals; see [R and Octave hosts](../docs/contracts/initial-full-refit-v1.md#r-and-octave-hosts). |
| Runtime integrator | `branch_merge_oof_graph.json`, `campaign_branch_merge_oof.json`, `fixtures/bundle/` | Validate FIT_CV, OOF stacking, REFIT bundle capture, and replay contracts. |
| Data-contract integrator | `fixtures/data/coordinator_data_plan_envelope_nir.json` | Use the shared `dag-ml-data` envelope fixture pinned by `scripts/validate_contracts.py`. |
| Provenance consumer | `generated/README.md` | Inspect generated bundle, prediction-cache, artifact-manifest, and research-provenance outputs. |

The [Methods repository](https://github.com/GBeurier/nirs4all-methods) owns the scientific qualification drivers under `benchmarks/cross_binding`.

Examples that become compatibility evidence must be added to the conformance
pack or parity oracle before release.
