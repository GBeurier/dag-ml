#!/usr/bin/env bash
# Run native Methods integration without a local runtime, linker dependency,
# sibling manifest, or sibling source dependency. The helper enables the
# published Methods dependency plus a compiler-only native-test selector.
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
core_manifest="$repo_root/crates/dag-ml-core/Cargo.toml"
library_path=${N4M_LIBRARY_PATH:-}
probe_only=false

if [[ "${1:-}" == "--probe" ]]; then
  probe_only=true
  shift
fi

if [[ -z "$library_path" ]]; then
  echo "N4M_LIBRARY_PATH must explicitly name the libn4m shared-library file" >&2
  exit 2
fi
if [[ "$library_path" != /* ]]; then
  echo "N4M_LIBRARY_PATH must be an absolute path" >&2
  exit 2
fi
if [[ ! -f "$library_path" ]]; then
  echo "N4M_LIBRARY_PATH must name a regular libn4m file (got $library_path)" >&2
  exit 2
fi
if [[ "$probe_only" == true ]]; then
  printf 'N4M_LIBRARY_PATH=%s\n' "$library_path"
  exit 0
fi

export N4M_LIBRARY_PATH="$library_path"

# One Methods runtime per build: `dynamic` (default) configures the file above;
# `linked` links libn4m from N4M_LIB_DIR, and the tests then accept
# N4M_LIBRARY_PATH only when it names the image the loader mapped.
case "${DAG_ML_METHODS_RUNTIME:-dynamic}" in
  dynamic) runtime_feature=methods-runtime-dynamic ;;
  linked)
    if [[ -z "${N4M_LIB_DIR:-}" ]]; then
      echo "DAG_ML_METHODS_RUNTIME=linked requires N4M_LIB_DIR" >&2
      exit 2
    fi
    runtime_feature=methods-runtime-linked
    ;;
  *)
    echo "DAG_ML_METHODS_RUNTIME must be dynamic or linked" >&2
    exit 2
    ;;
esac

# Keep the native runtime tests out of ordinary/all-feature package builds
# without copying a second manifest. The runtime feature selects only n4m;
# this compiler cfg selects the runtime-dependent tests in this checkout.
export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }--cfg feature=\"methods-optimizer-local\""

cd "$repo_root"
# Candidate dependencies may require an explicit, audited owner-source config
# before publication. Never silently rewrite package identities or manifests.
cargo_args=()
if [[ -n "${DAG_ML_LOCAL_CARGO_CONFIG:-}" ]]; then
  cargo_args+=(--config "$DAG_ML_LOCAL_CARGO_CONFIG")
fi
# Archive readers are separate bounded processes. Format 3 additionally needs
# DAG_ML_CURRENT_CORE_ORACLE built as tools/current-core-oracle/README.md says;
# the exact historical 0.4.3 process is never substituted for that reader.
cargo "${cargo_args[@]}" clippy --manifest-path "$core_manifest" --features "$runtime_feature" --all-targets -- -D warnings
cargo "${cargo_args[@]}" test --manifest-path "$core_manifest" --features "$runtime_feature" "$@"
