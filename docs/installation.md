# Installation and local checks

Use a clean source checkout and Rust through rustup. Python 3.11 or newer
supports the contract scripts and the Python binding. Use a project virtual
environment for Python dependencies.

## Minimal checkout

```bash
git clone https://github.com/GBeurier/dag-ml.git
cd dag-ml
rustup toolchain install stable 1.85.0 1.88.0
rustup component add --toolchain stable rustfmt clippy
cargo +stable fmt --all --check
cargo +stable run --locked -p dag-ml-cli -- validate-graph examples/minimal_graph.json
```

Choose the affected checks below. See `.github/workflows/ci.yml` for current
job configuration, pinned dependencies and platform matrices.

## Plan validation folds

Pass a JSON request to `dag-ml-cli plan-folds` to produce a validated FoldSet
for a declared training cohort. This interleaved request assigns samples to
folds in input order and preserves that order in the output membership arrays.

```bash
cat > fold-request.json <<'EOF'
{"kind":"interleaved","id":"example-cv","n_splits":2,"sample_ids":["s3","s1","s4","s2"]}
EOF
dag-ml-cli plan-folds --request fold-request.json --output folds.json
```

The validation samples are `["s3","s4"]` for `fold0` and `["s1","s2"]` for
`fold1`. Omit `--output` to print the JSON. For whole-group folds, set
`kind` to `grouped` and replace `sample_ids` with a `sample_groups` object
mapping each sample ID to its group and a `group_order` array listing every
observed group exactly once. Groups are assigned largest first, with
`group_order` breaking ties. For example, `["a","A"]` puts group `a` ahead of
group `A` when they have equal sizes. Both modes require at least two splits
and at least as many samples or groups as splits.

## Rust and shared contracts

```bash
cargo +1.85.0 check --workspace --exclude dag-ml-results --locked
cargo +1.88.0 check --workspace --all-targets --locked
cargo +stable clippy --locked --workspace --all-targets -- -D warnings
cargo +stable test --locked --workspace
cargo +1.88.0 check --manifest-path crates/dag-ml-py/Cargo.toml --locked
```

The 1.85 lane covers the control runtime. Results and the Python binding
use 1.88. The Python crate has its own lockfile
and is excluded from workspace checks. Use 1.88 or newer to build its wheel.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r scripts/requirements-contracts.txt
python scripts/validate_contracts.py
git clone --branch v0.3.3 https://github.com/GBeurier/dag-ml-data.git ../dag-ml-data
python scripts/validate_contracts.py --require-sibling --sibling-root ../dag-ml-data
python scripts/validate_abi_snapshot.py
python scripts/check_error_taxonomy.py
```

Use the paired change's DMD ref when changing shared contract bytes. Run
`python scripts/validate_release_metadata.py` and
`python scripts/release/check_publish_plan.py --dry-run` for packaging changes.

## Documentation

With the virtual environment active from the checkout root:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

## Binding checks

With the Python environment active and maturin installed, build and test an
installed DAG wheel. The paired smoke in CI additionally builds and installs
the DMD wheel and uses `scripts/smoke_python_integration.py`.

```bash
PYO3_PYTHON="$PWD/.venv/bin/python" cargo +stable test --locked --manifest-path crates/dag-ml-py/Cargo.toml
python -m maturin build --locked --release --features extension-module --manifest-path crates/dag-ml-py/Cargo.toml --out target/wheels
python scripts/smoke_python_wheel_metadata.py target/wheels/dag_ml-*.whl
python -m pip install target/wheels/dag_ml-*.whl
python scripts/smoke_python_bindings.py
```

With Node.js 20 or 22 and wasm-pack, build the Node and web targets separately.

```bash
dag_node="$PWD/target/wasm/dag-ml-wasm"
dag_web="$PWD/crates/dag-ml-wasm/pkg-web"
wasm-pack build crates/dag-ml-wasm --target nodejs --out-dir "$dag_node" --release
node scripts/smoke_wasm_bindings.cjs "$dag_node"
wasm-pack build crates/dag-ml-wasm --target web --out-dir "$dag_web" --release
node scripts/smoke_wasm_web_bindings.mjs "$dag_web"
(cd crates/dag-ml-wasm && wasm-pack pack --pkg-dir pkg-web .)
node scripts/smoke_wasm_tarball_metadata.mjs "$dag_web"
```

Use the CI integration commands for the paired browser packages and record
actual browser execution separately from Node running the web-target build.
For R, start with the source package's native library build and `R CMD check`.
For Octave or MATLAB, use the binding README's MEX build and adapter tests
with the exact native libraries under test.
