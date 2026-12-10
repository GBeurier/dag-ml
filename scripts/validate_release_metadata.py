#!/usr/bin/env python3
"""Validate release metadata across Cargo, Python and CI files."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import tomllib
from validate_abi_snapshot import main as validate_abi_snapshot

EXPECTED_CLAP_VERSION = "=4.5.53"
EXPECTED_CARGO_AUDIT_VERSION = "0.22.1"
EXPECTED_INDEXMAP_VERSION = "=2.13.1"
EXPECTED_RUST_VERSION = "1.85"
EXPECTED_RESULTS_RUST_VERSION = "1.88"
EXPECTED_RUST_TOOLCHAIN = f"{EXPECTED_RUST_VERSION}.0"
EXPECTED_ORACLE_TOOLCHAIN = "1.88.0"
EXPECTED_PYO3_VERSION = "0.29"
# ADR-18: dag-ml is dual-licensed under the canonical SPDX expression
# `CECILL-2.1 OR AGPL-3.0-or-later`. The same expression must be used verbatim
# across the Cargo workspace, the excluded PyO3 crate, and its pyproject so the
# crates.io/PyPI metadata stays self-consistent and SPDX-valid.
EXPECTED_LICENSE = "CECILL-2.1 OR AGPL-3.0-or-later"


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def fail(message: str) -> None:
    raise SystemExit(message)


def require(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def semver_to_pep440(version: str) -> str:
    match = re.fullmatch(
        r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
        r"(?:-(?P<pre>[A-Za-z]+)\.(?P<pre_n>0|[1-9]\d*))?",
        version,
    )
    if match is None:
        fail(f"unsupported SemVer shape: {version}")
    base = f"{match['major']}.{match['minor']}.{match['patch']}"
    pre = match["pre"]
    if pre is None:
        return base
    pre_map = {"alpha": "a", "beta": "b", "rc": "rc", "dev": ".dev"}
    pep_prefix = pre_map.get(pre)
    if pep_prefix is None:
        fail(f"unsupported SemVer prerelease label for Python package: {pre}")
    return f"{base}{pep_prefix}{match['pre_n']}"


def table_has_workspace_true(table: dict[str, Any], key: str) -> bool:
    value = table.get(key)
    return isinstance(value, dict) and value.get("workspace") is True


def validate_workspace(repo: Path) -> tuple[str, str, list[str]]:
    root = load_toml(repo / "Cargo.toml")
    workspace = root["workspace"]
    package = workspace["package"]
    version = package["version"]
    require(package["edition"] == "2021", "workspace edition must remain 2021")
    require(
        package["rust-version"] == EXPECTED_RUST_VERSION,
        f"workspace MSRV must remain {EXPECTED_RUST_VERSION}",
    )
    require(
        package["license"] == EXPECTED_LICENSE,
        f"workspace license must be {EXPECTED_LICENSE}",
    )
    require(package["readme"] == "README.md", "workspace readme must be README.md")
    members = workspace["members"]
    require(members, "workspace must declare members")
    workspace_deps = workspace["dependencies"]
    clap = workspace_deps.get("clap")
    require(
        isinstance(clap, dict) and clap.get("version") == EXPECTED_CLAP_VERSION,
        f"workspace clap must stay pinned to {EXPECTED_CLAP_VERSION}",
    )
    require(
        workspace_deps.get("pyo3") == EXPECTED_PYO3_VERSION,
        f"workspace pyo3 must stay pinned to {EXPECTED_PYO3_VERSION}",
    )
    require(
        "serde_yml" not in workspace_deps,
        "workspace must not depend on serde_yml due RustSec RUSTSEC-2025-0068",
    )
    if "yaml_serde" in workspace_deps:
        require(
            workspace_deps.get("indexmap") == EXPECTED_INDEXMAP_VERSION,
            f"workspace indexmap must stay pinned to {EXPECTED_INDEXMAP_VERSION}",
        )

    for member in members:
        manifest_path = repo / member / "Cargo.toml"
        manifest = load_toml(manifest_path)
        crate_package = manifest["package"]
        for key in [
            "version",
            "edition",
            "rust-version",
            "license",
            "authors",
            "repository",
            "homepage",
        ]:
            if key == "rust-version" and member == "crates/dag-ml-results":
                require(crate_package.get(key) == EXPECTED_RESULTS_RUST_VERSION, "Results must declare its patched-Parquet Rust 1.88 floor")
                continue
            require(
                table_has_workspace_true(crate_package, key),
                f"{manifest_path}: package.{key} must inherit from workspace",
            )
        if member.endswith("-wasm"):
            require(
                table_has_workspace_true(manifest["dependencies"], "wasm-bindgen"),
                f"{manifest_path}: wasm-bindgen must inherit from workspace",
            )

    for dep_name, dep in workspace_deps.items():
        if not isinstance(dep, dict) or "path" not in dep:
            continue
        require(
            dep.get("version") == version,
            f"workspace dependency {dep_name} must pin version {version}",
        )
        require(
            (repo / dep["path"] / "Cargo.toml").is_file(),
            f"workspace dependency {dep_name} path does not point to a crate",
        )
    return package["repository"].removesuffix("/").split("/")[-1], version, members


def validate_python(
    repo: Path, repo_name: str, version: str, *, release: bool = False
) -> None:
    py_crate = repo / "crates" / f"{repo_name}-py"

    # The PyO3 crate is excluded from the workspace (its abi3-py311 floor would
    # force a Python>=3.11 host for `cargo test --workspace`/`cargo llvm-cov`),
    # so it carries literal metadata + pinned deps instead of inheriting from
    # the workspace. The only permitted development drift is the next patch's
    # dev.0 wheel; a release must match the workspace exactly.
    cargo_path = py_crate / "Cargo.toml"
    require(cargo_path.is_file(), f"missing Python crate manifest: {cargo_path}")
    cargo = load_toml(cargo_path)
    cargo_package = cargo["package"]
    version_parts = [int(part) for part in version.split(".")]
    require(len(version_parts) == 3, "workspace version must be stable SemVer")
    candidate = f"{version_parts[0]}.{version_parts[1]}.{version_parts[2] + 1}-dev.0"
    binding_version = cargo_package.get("version")
    require(
        binding_version == version or (not release and binding_version == candidate),
        f"{cargo_path}: package.version must be {version}"
        + (
            " for a release" if release else f" or the next-patch candidate {candidate}"
        ),
    )
    python_lock = load_toml(py_crate / "Cargo.lock")
    locked_binding = [
        package
        for package in python_lock["package"]
        if package["name"] == f"{repo_name}-py"
    ]
    require(
        len(locked_binding) == 1 and locked_binding[0]["version"] == binding_version,
        f"{py_crate / 'Cargo.lock'}: Python crate version must match its manifest",
    )
    require(
        cargo_package.get("rust-version") == EXPECTED_RESULTS_RUST_VERSION,
        f"{cargo_path}: package.rust-version must be {EXPECTED_RESULTS_RUST_VERSION}",
    )
    require(
        cargo_package.get("edition") == "2021",
        f"{cargo_path}: package.edition must be 2021",
    )
    require(
        cargo_package.get("license") == EXPECTED_LICENSE,
        f"{cargo_path}: package.license must be {EXPECTED_LICENSE}",
    )
    require(
        cargo_package.get("publish") is False,
        f"{cargo_path}: excluded wheel crate must set publish = false",
    )
    cargo_deps = cargo["dependencies"]
    pyo3 = cargo_deps.get("pyo3")
    require(isinstance(pyo3, dict), f"{cargo_path}: pyo3 dependency must be a table")
    require(
        pyo3.get("version") == EXPECTED_PYO3_VERSION,
        f"{cargo_path}: pyo3 must stay pinned to {EXPECTED_PYO3_VERSION}",
    )
    require(
        "abi3-py311" in pyo3.get("features", []),
        f"{cargo_path}: Python extension must use abi3-py311",
    )
    core_dep = cargo_deps.get(f"{repo_name}-core")
    require(
        isinstance(core_dep, dict),
        f"{cargo_path}: {repo_name}-core dependency must be a table",
    )
    require(
        core_dep.get("version") == version,
        f"{cargo_path}: {repo_name}-core dependency must pin version {version}",
    )
    require(
        core_dep.get("path") == f"../{repo_name}-core",
        f"{cargo_path}: {repo_name}-core dependency must use path ../{repo_name}-core",
    )

    pyproject_path = py_crate / "pyproject.toml"
    require(pyproject_path.is_file(), f"missing Python pyproject: {pyproject_path}")
    pyproject = load_toml(pyproject_path)
    project = pyproject["project"]
    pep440_version = semver_to_pep440(binding_version)
    require(project["name"] == repo_name, f"{pyproject_path}: project.name mismatch")
    require(
        project["version"] == pep440_version,
        f"{pyproject_path}: project.version must be {pep440_version}",
    )
    require(
        project["requires-python"] == ">=3.11", "Python package must require >=3.11"
    )
    require(
        "maturin>=1.13,<2" in pyproject["build-system"]["requires"],
        "pyproject build-system must pin maturin>=1.13,<2",
    )
    require(
        project["license"] == EXPECTED_LICENSE,
        f"Python package license must be {EXPECTED_LICENSE}",
    )
    require(
        project["license-files"] == ["LICENSE"], "Python package must include LICENSE"
    )
    maturin = pyproject["tool"]["maturin"]
    module_prefix = repo_name.replace("-", "_")
    module_suffix = f"_{module_prefix}"
    require(
        maturin["module-name"] == f"{module_prefix}.{module_suffix}",
        "maturin module-name mismatch",
    )
    require(
        maturin["python-source"] == "python", "maturin python-source must be python"
    )
    require(
        "extension-module" in maturin["features"],
        "maturin features must include extension-module",
    )
    require(
        (py_crate / "python" / module_prefix / "py.typed").is_file(), "missing py.typed"
    )
    require(
        (py_crate / "python" / module_prefix / "__init__.pyi").is_file(),
        "missing stub file",
    )


def validate_ci(repo: Path) -> None:
    workflow = (repo / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    require(
        f'CARGO_AUDIT_VERSION: "{EXPECTED_CARGO_AUDIT_VERSION}"' in workflow,
        "CI must pin CARGO_AUDIT_VERSION",
    )
    require('MATURIN_VERSION: "1.13.3"' in workflow, "CI must pin MATURIN_VERSION")
    require(
        f'RUST_MSRV: "{EXPECTED_RUST_TOOLCHAIN}"' in workflow,
        "CI must pin RUST_MSRV",
    )
    require('WASM_PACK_VERSION: "0.15.0"' in workflow, "CI must pin WASM_PACK_VERSION")
    runtime_job = re.search(r"(?ms)^  msrv:\n(.*?)(?=^  [\w-]+:\n|\Z)", workflow)
    require(runtime_job is not None, "CI must retain the runtime MSRV job")
    runtime_source = runtime_job.group(1)
    require(
        "toolchain: ${{ env.RUST_MSRV }}" in runtime_source,
        "CI must install the pinned MSRV toolchain",
    )
    require(
        "run: cargo check --workspace --exclude dag-ml-results --locked\n" in runtime_source,
        "CI must check runtime targets on the pinned MSRV with its lock",
    )
    require(
        f'RUST_ORACLE_TOOLCHAIN: "{EXPECTED_ORACLE_TOOLCHAIN}"' in workflow,
        "CI must pin the historical Core oracle toolchain",
    )
    oracle_job = re.search(
        r"(?ms)^  oracle-targets:\n(.*?)(?=^  [\w-]+:\n|\Z)", workflow
    )
    require(oracle_job is not None, "CI must retain all historical oracle targets")
    oracle_source = oracle_job.group(1)
    require(
        "toolchain: ${{ env.RUST_ORACLE_TOOLCHAIN }}" in oracle_source,
        "CI must use the historical Core oracle toolchain for all targets",
    )
    require(
        "run: cargo check --workspace --all-targets --locked\n" in oracle_source,
        "CI must retain the locked all-targets check for the historical oracle",
    )
    require(
        "scripts/smoke_python_wheel_metadata.py" in workflow,
        "CI must validate Python wheel metadata",
    )
    require(
        "scripts/smoke_wasm_tarball_metadata.mjs" in workflow,
        "CI must validate npm tarball metadata",
    )
    require(
        "scripts/validate_abi_snapshot.py" in workflow,
        "CI must validate the public ABI snapshot",
    )
    require(
        "scripts/check_deprecations.py" in workflow,
        "CI must enforce ADR-14 managed-debt rules",
    )
    require(
        "scripts/check_public_docs.py" in workflow,
        "CI must enforce the public Rust documentation ratchet",
    )
    require(
        "scripts/check_error_taxonomy.py" in workflow,
        "CI must enforce ADR-11 error taxonomy metadata",
    )
    require(
        'cargo install cargo-audit --version "$CARGO_AUDIT_VERSION" --locked'
        in workflow,
        "CI must install the pinned cargo-audit",
    )
    require(
        "cargo audit --deny unsound" in workflow
        and "cargo audit --deny warnings" not in workflow,
        "CI must run cargo audit failing on vulnerabilities and unsound advisories only",
    )
    require(
        "scripts/release/check_publish_plan.py --package" in workflow,
        "CI must package Cargo crates",
    )
    require(
        "run: cargo build --workspace --locked\n" in workflow,
        "CI must build the locked workspace before packaging",
    )
    require(
        "scripts/release/check_publish_plan.py --dry-run" in workflow,
        "CI must dry-run publishable Cargo root crates",
    )
    require(
        'RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps' in workflow,
        "CI must gate rustdoc warnings",
    )
    require(
        "wasm-pack pack --pkg-dir pkg-web ." in workflow,
        "CI must pack web WASM packages",
    )
    require(
        'RUSTFLAGS: "-Zsanitizer=address"' in workflow,
        "CI must run a C ABI AddressSanitizer lane",
    )
    require(
        "cargo test -p dag-ml-capi --lib -Zbuild-std --target x86_64-unknown-linux-gnu"
        in workflow,
        "CI must exercise dag-ml-capi unit tests under AddressSanitizer",
    )


def validate_local_publication_guards(repo: Path) -> None:
    """Require reusable release CI and immutable recovery before publication.

    Historical local qualification remains evidence, not a publisher gate.
    Current scientific and extracted-artifact evidence is qualified separately.
    """
    python_condition = (
        "${{ (startsWith(github.ref, 'refs/tags/v') && !contains(github.ref_name, '-') "
        "&& github.event_name != 'workflow_dispatch') || (github.event_name == "
        "'workflow_dispatch' && inputs.release_source_tag != '' && !inputs.development_candidate) }}"
    )
    rules = [
        (
            "release-python.yml", "publish-pypi",
            r"(?m)^      - uses: pypa/gh-action-pypi-publish@",
            python_condition, None,
        ),
        (
            "release-python.yml", "github-release",
            r"(?m)^      - uses: softprops/action-gh-release@",
            python_condition, None,
        ),
        (
            "release-crates.yml", "publish-crates",
            r"(?m)^          python scripts/release/publish_crates\.py ",
            None, None,
        ),
        (
            "release-npm.yml", "build-and-publish",
            r"(?m)^            npm publish --access public$",
            None, "steps.gate.outputs.do == 'true'",
        ),
    ]
    for filename, job_id, writer_pattern, job_condition, writer_condition in rules:
        source = (repo / ".github/workflows" / filename).read_text(encoding="utf-8")
        require(
            "scripts/verify_local_qualification.py" not in source,
            f"{filename}: historical local qualification must not gate publication or recovery",
        )
        jobs = dict(re.findall(r"(?ms)^  ([\w-]+):\n(.*?)(?=^  [\w-]+:\n|\Z)", source))
        qualify = jobs.get("qualify", "")
        require(
            re.search(r"(?m)^    uses: \./\.github/workflows/ci\.yml$", qualify)
            and not re.search(r"(?m)^    (?:continue-on-error|if):", qualify),
            f"{filename}: release qualification must use mandatory reusable CI",
        )
        job = jobs.get(job_id)
        require(job is not None, f"{filename}: required publication job {job_id} is missing")
        # Every current writer directly depends on qualify, in scalar or block-list form.
        needs = re.search(r"(?m)^    needs: ([^\n]+)$", job)
        needs_list = re.search(r"(?m)^    needs:\n((?:      - [\w-]+\n)+)", job)
        dependencies = (
            re.findall(r"[\w-]+", needs.group(1)) if needs else
            re.findall(r"      - ([\w-]+)\n", needs_list.group(1)) if needs_list else []
        )
        require(
            "qualify" in dependencies and not re.search(r"(?m)^    continue-on-error:", job),
            f"{filename}/{job_id}: publication requires successful release qualification",
        )
        require(
            re.findall(r"(?m)^    if: (.*)$", job)
            == ([] if job_condition is None else [job_condition]),
            f"{filename}/{job_id}: publication condition must preserve successful qualification",
        )
        starts = list(re.finditer(r"(?m)^      - ", job))
        steps = [
            job[match.start():starts[index + 1].start() if index + 1 < len(starts) else None]
            for index, match in enumerate(starts)
        ]
        writers = [index for index, step in enumerate(steps) if re.search(writer_pattern, step)]
        require(len(writers) == 1, f"{filename}/{job_id}: publication writer must be unique")
        writer = steps[writers[0]]
        require(
            not re.search(r"(?m)^        continue-on-error:", writer)
            and re.findall(r"(?m)^        if: (.*)$", writer)
            == ([] if writer_condition is None else [writer_condition]),
            f"{filename}/{job_id}: publication condition must preserve the guarded writer",
        )
        if filename != "release-crates.yml":
            guards = [
                index for index, step in enumerate(steps)
                if step.startswith("      - name: Verify immutable recovery source\n")
            ]
            require(
                len(guards) == 1 and guards[0] < writers[0],
                f"{filename}/{job_id}: immutable recovery source must precede publication",
            )
            guard = steps[guards[0]]
            required_lines = (
                "          set -euo pipefail",
                r'          [[ "$RELEASE_SOURCE_TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]',
                '          [[ "$EXPECTED_SOURCE_SHA" =~ ^[0-9a-f]{40}$ ]]',
                '          [[ "$DEVELOPMENT_CANDIDATE" != "true" ]]',
                '          test "$(git rev-parse HEAD)" = "$EXPECTED_SOURCE_SHA"',
                '          test "$(git rev-parse "$RELEASE_SOURCE_TAG^{commit}")" = "$EXPECTED_SOURCE_SHA"',
            )
            require(
                not re.search(r"(?m)^        continue-on-error:", guard)
                and re.findall(r"(?m)^        if: (.*)$", guard)
                == ["inputs.release_source_tag != ''"]
                and all(line in guard.splitlines() for line in required_lines),
                f"{filename}/{job_id}: immutable recovery source guard is incomplete or bypassed",
            )

    # Preserve the historical policy's extracted-package evidence obligations.
    # Its old test-count threshold is not the current artifact gate's acceptance count.
    policy_path = repo / "qualification/policy.json"
    if policy_path.exists():
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        package_gates = [
            gate
            for gate in policy.get("gates", [])
            if gate.get("id") == "core-package-extract"
        ]
        require(
            len(package_gates) == 1,
            "local qualification policy must retain the extracted Core package gate",
        )
        gate = package_gates[0]
        require(
            "linux" in gate.get("hosts", [])
            and gate.get("commands", {}).get("linux")
            == ["bash", "scripts/test_core_package_extract.sh"]
            and gate.get("minimum_passed", 0) >= 920
            and "scripts/test_core_package_extract.sh" in gate.get("input_paths", [])
            and "scripts/test_core_package_extract.sh"
            not in gate.get("input_exclusions", [])
            and gate.get("requires_provenance") is True,
            "local qualification policy must preserve extracted Core package tests and provenance",
        )


def validate_governance(repo: Path, repo_name: str) -> None:
    required_files = [
        "CHANGELOG.md",
        "CODEOWNERS",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/dependabot.yml",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/contract_change.yml",
        "examples/README.md",
        "scripts/check_deprecations.py",
        "scripts/check_error_taxonomy.py",
        "scripts/check_public_docs.py",
        "scripts/release/check_publish_plan.py",
    ]
    for relative_path in required_files:
        require(
            (repo / relative_path).is_file(),
            f"missing governance file: {relative_path}",
        )

    codeowners = (repo / "CODEOWNERS").read_text(encoding="utf-8")
    require("* @GBeurier" in codeowners, "CODEOWNERS must assign default ownership")
    require(
        "/docs/contracts/ @GBeurier" in codeowners,
        "CODEOWNERS must cover shared contract artifacts",
    )
    require(
        "/.github/workflows/ @GBeurier" in codeowners,
        "CODEOWNERS must cover CI workflows",
    )

    dependabot = (repo / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    for ecosystem in ['"cargo"', '"github-actions"', '"pip"']:
        require(
            f"package-ecosystem: {ecosystem}" in dependabot,
            f"dependabot must cover {ecosystem}",
        )
    require(
        f'directory: "/crates/{repo_name}-py"' in dependabot,
        "dependabot must cover the Python binding crate",
    )

    pull_request_template = (repo / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(
        encoding="utf-8"
    )
    for command in [
        "cargo clippy --workspace --all-targets -- -D warnings",
        "scripts/validate_contracts.py",
        "scripts/check_error_taxonomy.py",
        "scripts/check_deprecations.py",
        "scripts/check_public_docs.py",
        "scripts/release/check_publish_plan.py",
        "scripts/validate_release_metadata.py",
        "scripts/validate_abi_snapshot.py",
    ]:
        require(
            command in pull_request_template,
            f"PR template must require {command}",
        )
    require(
        "CHANGELOG.md" in pull_request_template,
        "PR template must require changelog review",
    )

    examples_readme = (repo / "examples" / "README.md").read_text(encoding="utf-8")
    require(
        "Audience" in examples_readme and "Purpose" in examples_readme,
        "examples/README.md must include an audience matrix",
    )


def validate_methods_hpo_docs(repo: Path) -> None:
    core = load_toml(repo / "crates" / "dag-ml-core" / "Cargo.toml")
    features = core.get("features", {})
    require(
        features.get("methods-optimizer") == ["dep:n4m"],
        "dag-ml-core must expose the published methods-optimizer feature",
    )
    require(
        features.get("methods-runtime-dynamic") == ["methods-optimizer", "n4m/dynamic"]
        and features.get("methods-runtime-linked") == ["methods-optimizer", "n4m/linked"],
        "dag-ml-core must select the Methods runtime only through the exclusive "
        "methods-runtime-dynamic/methods-runtime-linked features",
    )
    binding = core.get("dependencies", {}).get("n4m")
    require(isinstance(binding, dict), "dag-ml-core must declare its n4m dependency")
    binding_version = binding.get("version")
    require(
        isinstance(binding_version, str)
        and re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)", binding_version) is not None,
        "dag-ml-core must depend on n4m at minor granularity (MAJOR.MINOR caret range)",
    )
    require(
        "nirs4all_archive_core" not in core.get("dev-dependencies", {}),
        "the historical Core oracle must not be linked into the public runtime workspace",
    )
    historical = load_toml(repo / "tools" / "historical-core-oracle" / "Cargo.toml")
    require(historical.get("package", {}).get("publish") is False, "historical oracle must never be published")
    archive_core = historical.get("dependencies", {}).get("nirs4all_archive_core")
    require(
        archive_core == {"package": "nirs4all", "version": "=0.4.3"},
        "Archive V2 dev bridge must pin the documented registry baseline =0.4.3",
    )
    current = load_toml(repo / "tools" / "current-core-oracle" / "Cargo.toml")
    require(current.get("package", {}).get("publish") is False, "current oracle must never be published")
    require(
        current.get("dependencies", {}).get("nirs4all_archive_core")
        == {"package": "nirs4all", "version": "=0.4.6"},
        "N4MM V3 oracle must pin the documented current reader =0.4.6",
    )
    active_core_refs = []
    for manifest in sorted(repo.rglob("Cargo.toml")):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if 'package = "nirs4all"' in line:
                active_core_refs.append(
                    (manifest.relative_to(repo).as_posix(), line.strip())
                )
    require(
        active_core_refs
        == [
            (
                "tools/current-core-oracle/Cargo.toml",
                'nirs4all_archive_core = { package = "nirs4all", version = "=0.4.6" }',
            ),
            (
                "tools/historical-core-oracle/Cargo.toml",
                'nirs4all_archive_core = { package = "nirs4all", version = "=0.4.3" }',
            )
        ],
        "only the exact isolated Archive V2/V3 oracle baselines may reference nirs4all in active manifests",
    )

    python_lock = load_toml(repo / "crates" / "dag-ml-py" / "Cargo.lock")
    locked_n4m = [
        package
        for package in python_lock.get("package", [])
        if package.get("name") == "n4m"
    ]
    require(
        len(locked_n4m) == 1
        and str(locked_n4m[0].get("version", "")).startswith(f"{binding_version}.")
        and locked_n4m[0].get("source")
        == "registry+https://github.com/rust-lang/crates.io-index",
        "standalone Python binding must lock the contracted crates.io n4m version",
    )

    docs = (repo / "docs" / "HPO_METHODS_ADAPTER.md").read_text(encoding="utf-8")
    normalized_docs = " ".join(docs.split())
    require(
        "opt-in public `methods-optimizer` Cargo feature" in normalized_docs,
        "HPO docs must describe the published methods-optimizer feature",
    )
    require(
        f"through the `n4m` {binding_version} binding" in normalized_docs,
        "HPO docs must match the published n4m dependency version",
    )
    require(
        "Default builds leave that feature disabled and refuse HPO" in normalized_docs,
        "HPO docs must retain the default fail-closed contract",
    )
    require(
        "no public `methods-optimizer` Cargo feature" not in normalized_docs,
        "HPO docs still claim that the published feature does not exist",
    )
    require(
        "methods-optimizer-local" not in features,
        "dag-ml-core must not publish its compiler-only native test selector",
    )
    require(
        not (repo / "crates" / "dag-ml-core" / "Cargo.toml.methods-local").exists(),
        "dag-ml-core must not restore the sibling manifest overlay",
    )
    require(
        "There is no sibling manifest or sibling source dependency" in normalized_docs,
        "HPO docs must state the overlay-free integration contract",
    )
    require(
        "standalone `dag-ml-py` maturin workspace both lock that binding"
        in normalized_docs,
        "HPO docs must describe the standalone Python lock contract",
    )
    require(
        '`nirs4all_archive_core = "=0.4.3"` development dependency is a registry baseline'
        in normalized_docs
        and "must not be presented as cross-source Core qualification"
        in normalized_docs,
        "HPO docs must distinguish the Archive V2 registry baseline from train Core",
    )
    ci = (repo / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    require(
        "python -m maturin build --release --locked --features extension-module" in ci,
        "CI must build the standalone Python wheel from its tracked lockfile",
    )
    release = (repo / ".github" / "workflows" / "release-python.yml").read_text(
        encoding="utf-8"
    )
    require(
        "args: --release --locked --out dist" in release,
        "Python wheel release job must enforce the tracked lockfile",
    )


def validate_docs_site(repo: Path, repo_name: str) -> None:
    required_files = [
        "docs/conf.py",
        "docs/index.md",
        "docs/installation.md",
        "docs/requirements.txt",
    ]
    for relative_path in required_files:
        require(
            (repo / relative_path).is_file(), f"missing docs site file: {relative_path}"
        )

    requirements = (repo / "docs" / "requirements.txt").read_text(encoding="utf-8")
    for package in ["sphinx", "myst-parser", "sphinx-copybutton", "sphinx-design"]:
        require(package in requirements, f"docs requirements must include {package}")

    conf = (repo / "docs" / "conf.py").read_text(encoding="utf-8")
    for extension in ["myst_parser", "sphinx_copybutton", "sphinx_design"]:
        require(extension in conf, f"Sphinx config must enable {extension}")
    require('html_theme = "alabaster"' in conf, "Sphinx config must set a stable theme")

    index = (repo / "docs" / "index.md").read_text(encoding="utf-8")
    rustdoc_crate = f"{repo_name}-core"
    require(
        f"https://docs.rs/{rustdoc_crate}/latest/" in index,
        "docs landing page must link to the Rust core API reference",
    )
    require(
        "contracts/README" in index and "adr/README" in index,
        "docs landing page must include contracts and ADR navigation",
    )

    workflow = (repo / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    require("name: Documentation site" in workflow, "CI must include a docs-site job")
    require(
        "python -m pip install -r docs/requirements.txt" in workflow,
        "CI must install docs dependencies from docs/requirements.txt",
    )
    require(
        "sphinx-build -W --keep-going -b html docs docs/_build/html" in workflow,
        "CI must build the Sphinx docs with warnings denied",
    )


def main() -> None:
    require(
        sys.argv[1:] in ([], ["--release"]),
        "usage: validate_release_metadata.py [--release]",
    )
    release = sys.argv[1:] == ["--release"]
    repo = Path(__file__).resolve().parents[1]
    repo_name, version, _members = validate_workspace(repo)
    validate_abi_snapshot()
    validate_python(repo, repo_name, version, release=release)
    r_description = (repo / "bindings/r/DESCRIPTION").read_text(encoding="utf-8")
    r_version = re.search(r"(?m)^Version:\s*(\S+)", r_description)
    require(
        r_version is not None and r_version.group(1) == version,
        "R DESCRIPTION version must match the Cargo workspace",
    )
    validate_ci(repo)
    validate_local_publication_guards(repo)
    validate_governance(repo, repo_name)
    validate_docs_site(repo, repo_name)
    validate_methods_hpo_docs(repo)
    print(f"validated release metadata for {repo_name} {version}")


if __name__ == "__main__":
    main()
