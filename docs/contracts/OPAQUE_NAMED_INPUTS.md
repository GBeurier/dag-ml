# Opaque named model inputs

A Pipeline DSL model may declare one or more required external data ports. Each port
declares one representation, one type, a stable logical source ID, and
`metadata.opaque: true`. The identifiers describe the provider/controller contract.
Owner descriptors define layout, axes, units, masks, category and allele ordering,
and payload compatibility. For example, a provider and controller can agree on
this port declaration.

```json
{
  "name": "series",
  "accepted_representations": ["series_ragged"],
  "accepted_types": ["time_series"],
  "metadata": {
    "source_id": "series",
    "opaque": true
  }
}
```

All ports in an opaque declaration use this form. Distinct names and source IDs,
a separate target `y`, and exactly one relation-attested DataBinding per port
are required. The controller's `data_requirements` and input ports must match
the compiled declaration. Each DataBinding supplies the concrete representation,
source and schema, plan and relation fingerprints. An opaque declaration does
not embed fingerprints from a particular cohort. The fixed dense named-input
profile retains its existing requirements. Omitting `model_input` retains the
ordinary single-X path.

The DMD envelope's `schema_fingerprint` identifies the canonical DatasetSchema.
It includes dataset identities and source descriptors. It is distinct from a
feature-only descriptor digest, the plan fingerprint, and view content. A host
adapter must resolve and check the actual current owner descriptor before attesting
the view. Replay binds the recorded execution schema and uses the separately
attested PREDICT cohort for current sample identities. A provider that can establish
source descriptor compatibility may serve a new target-free cohort. A changed
recorded schema or a mismatching view receipt is refused.

An external RuntimeDataProvider materializes and selects its own opaque handles.
It returns a receipt with the binding's schema fingerprint, a content fingerprint,
the request key, and the exact ordered sample IDs. For each phase, named input
views must agree across sources on the requested partition and sample order.
Validation and external-test companion views stay separate from the fit input.
Fitting also requires an attested, complete data identity with the same target
content fingerprint across the ports. Declared target-missing members stay outside
the fitting and scoring universe. The external model controller returns ordered
view consumption evidence. The owner remains responsible for target validity,
feature decoding, time cutoff semantics, and model operations.

| Path | Operation demonstrated by the Rust host fixture |
| --- | --- |
| Six individual source examples and one joint cohort | Plan and scoped target-free PREDICT interface. |
| Mixed cohort with a host-owned category vocabulary | FIT_CV view isolation, validation prediction, native OOF scoring. |
| Joint cohort with a caller-provided artifact store | Cold PREDICT bundle admission and changed-schema refusal. |
| Existing fixed dense and external U07 profiles | Their own supported operations and qualification procedures. |

The opaque port declaration does not select an operator or confer a capability to
fit, score, predict, or replay a particular owner payload. The host supplies those
capabilities through its manifest, runtime controller and artifact store. The
fixture host uses illustrative values and provides neither a forecasting estimator
nor production qualification of the owner formats. The external U07 execution profile
has separate source, estimator and artifact requirements.

Run the standalone public Rust fixture with
`cargo test --locked -p dag-ml-core --test opaque_named_inputs`. The [IO provider example](https://github.com/GBeurier/dag-ml/tree/v0.6.0/tools/io-provider-example) runs the six
individual routes and the mixed route with published IO and DMD crates and their
original data fixtures.

The schema describes port syntax. Compilation additionally requires a model node for opaque ports.
