# Third-Party Notices — dag-ml

`dag-ml` is distributed under `CeCILL-2.1 OR AGPL-3.0-or-later`. It does **not** vendor the
components below — they are pulled from their official distributions — but their licenses are
acknowledged here as a courtesy and for compliance. Licenses are reported on a best-effort basis;
the authoritative text always ships with each upstream project.

It is built on the Rust crate ecosystem; the overwhelming majority of its dependencies are
published under permissive licenses — predominantly **MIT** and/or **Apache-2.0**, with a few
under **BSD** terms. Principal direct dependencies include:

| Component | License (SPDX) | Upstream |
|---|---|---|
| `serde`, `serde_json` | MIT OR Apache-2.0 | https://github.com/serde-rs |
| `anyhow`, `thiserror` | MIT OR Apache-2.0 | https://github.com/dtolnay |
| `clap` | MIT OR Apache-2.0 | https://github.com/clap-rs/clap |
| `indexmap` | MIT OR Apache-2.0 | https://github.com/indexmap-rs/indexmap |
| `sha2` (RustCrypto) | MIT OR Apache-2.0 | https://github.com/RustCrypto/hashes |
| `tracing`, `tracing-subscriber` | MIT | https://github.com/tokio-rs/tracing |
| `pyo3` (Python binding) | MIT OR Apache-2.0 | https://github.com/PyO3/pyo3 |
| `wasm-bindgen` (WASM binding) | MIT OR Apache-2.0 | https://github.com/rustwasm/wasm-bindgen |
| `prost` (optional ONNX linear graph inspection) | Apache-2.0 | https://github.com/tokio-rs/prost |
| ONNX 1.20.1 message definitions (wire field numbers and types) | Apache-2.0 | https://github.com/onnx/onnx/blob/v1.20.1/onnx/onnx-ml.proto |

The `onnx-linear` feature uses a handwritten subset of these field definitions.
It includes neither generated ONNX code nor an inference runtime.

For the exhaustive, version-pinned dependency tree and its licenses, run:

```
cargo tree
cargo deny check licenses   # if cargo-deny is configured
```

License-family texts are bundled under [`LICENSES/`](LICENSES/): MIT, Apache-2.0, BSD-3-Clause.
