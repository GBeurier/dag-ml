from __future__ import annotations

import os
import subprocess
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 in the current workspace.
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "test_methods_optimizer_local.sh"


def _probe(library_path: str | None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if library_path is None:
        env.pop("N4M_LIBRARY_PATH", None)
    else:
        env["N4M_LIBRARY_PATH"] = library_path
    return subprocess.run(
        [str(SCRIPT), "--probe"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_probe_requires_an_explicit_absolute_runtime_file(tmp_path: Path) -> None:
    missing = _probe(None)
    assert missing.returncode == 2
    assert "N4M_LIBRARY_PATH must explicitly name" in missing.stderr

    relative = _probe("libn4m.so")
    assert relative.returncode == 2
    assert "must be an absolute path" in relative.stderr

    runtime = tmp_path / "libn4m.so"
    runtime.write_bytes(b"test runtime")
    accepted = _probe(str(runtime))
    assert accepted.returncode == 0
    assert accepted.stdout == f"N4M_LIBRARY_PATH={runtime}\n"


def test_ci_and_local_selector_use_the_published_dynamic_binding() -> None:
    primary = tomllib.loads(
        (ROOT / "crates" / "dag-ml-core" / "Cargo.toml").read_text(encoding="utf-8")
    )
    dependency = primary["dependencies"]["n4m"]
    assert dependency["version"] == "0.6"
    assert dependency["default-features"] is False
    # The runtime is chosen only through the exclusive features below.
    assert "features" not in dependency
    assert "git" not in dependency
    assert "path" not in dependency
    features = primary["features"]
    assert features["default"] == []
    assert features["methods-optimizer"] == ["dep:n4m"]
    assert features["methods-runtime-dynamic"] == ["methods-optimizer", "n4m/dynamic"]
    assert features["methods-runtime-linked"] == ["methods-optimizer", "n4m/linked"]
    assert "methods-optimizer-local" not in features
    python_manifest = tomllib.loads(
        (ROOT / "crates" / "dag-ml-py" / "Cargo.toml").read_text(encoding="utf-8")
    )
    assert python_manifest["features"]["methods-optimizer"] == [
        "dag-ml-core/methods-runtime-dynamic"
    ]
    assert not (ROOT / "crates" / "dag-ml-core" / "Cargo.toml.methods-local").exists()

    assert "nirs4all_archive_core" not in primary.get("dev-dependencies", {})
    for oracle, version in [("historical", "0.4.3"), ("current", "0.4.6")]:
        manifest = tomllib.loads(
            (ROOT / "tools" / f"{oracle}-core-oracle" / "Cargo.toml").read_text()
        )
        assert manifest["package"]["publish"] is False
        assert manifest["dependencies"]["nirs4all_archive_core"] == {
            "package": "nirs4all", "version": f"={version}"
        }

    helper = SCRIPT.read_text(encoding="utf-8")
    assert "dynamic) runtime_feature=methods-runtime-dynamic" in helper
    assert "runtime_feature=methods-runtime-linked" in helper
    assert '--features "$runtime_feature" --all-targets' in helper
    assert 'feature=\\"methods-optimizer-local\\"' in helper

    # Tracked lockfiles record only the crates.io package, never a local owner
    # source. They move to the 0.6 series with `cargo update -p n4m` once
    # n4m 0.6.0 is published.
    for lock_path in [ROOT / "Cargo.lock", ROOT / "crates" / "dag-ml-py" / "Cargo.lock"]:
        lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
        locked_n4m = [package for package in lock["package"] if package["name"] == "n4m"]
        assert len(locked_n4m) == 1
        assert locked_n4m[0]["source"] == (
            "registry+https://github.com/rust-lang/crates.io-index"
        )
        assert len(locked_n4m[0]["checksum"]) == 64

    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    methods_job = workflow.split("  methods-build:", maxsplit=1)[1].split(
        "\n  sanitizer:", maxsplit=1
    )[0]
    assert "cargo clippy --locked" in methods_job
    assert (
        "--manifest-path crates/dag-ml-core/Cargo.toml --features methods-runtime-dynamic"
        in methods_job
    )
    assert (
        "--manifest-path crates/dag-ml-py/Cargo.toml --features methods-optimizer"
        in methods_job
    )
    assert "N4M_LIBRARY_PATH:" not in methods_job
    assert "N4M_METHODS_REPO" not in methods_job
    assert "N4M_BINDING_SHA" not in methods_job

    assert (
        "python -m maturin build --release --locked --features extension-module"
        in workflow
    )
    release_workflow = (
        ROOT / ".github" / "workflows" / "release-python.yml"
    ).read_text(encoding="utf-8")
    assert "args: --release --locked --out dist" in release_workflow


def test_hpo_docs_match_the_published_fail_closed_feature_contract() -> None:
    primary = tomllib.loads(
        (ROOT / "crates" / "dag-ml-core" / "Cargo.toml").read_text(encoding="utf-8")
    )
    binding_version = primary["dependencies"]["n4m"]["version"]
    docs = (ROOT / "docs" / "HPO_METHODS_ADAPTER.md").read_text(encoding="utf-8")
    normalized_docs = " ".join(docs.split())

    assert "opt-in public `methods-optimizer` Cargo feature" in normalized_docs
    assert f"through the `n4m` {binding_version} binding" in normalized_docs
    assert "That feature is runtime-neutral" in normalized_docs
    assert "n4m 0.6.0 is not yet on crates.io" in normalized_docs
    assert (
        "Default builds leave that feature disabled and refuse HPO" in normalized_docs
    )
    assert "no public `methods-optimizer` Cargo feature" not in normalized_docs
    assert (
        "There is no sibling manifest or sibling source dependency" in normalized_docs
    )
    assert (
        '`nirs4all_archive_core = "=0.4.3"` development dependency' in normalized_docs
    )
    assert "must not be presented as cross-source Core qualification" in normalized_docs
