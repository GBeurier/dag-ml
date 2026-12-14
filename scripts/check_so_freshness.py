#!/usr/bin/env python3
"""Guard source imports against a stale native extension.

Ignored local extensions require the native bytes from a locked release wheel
and Rust input hashes measured before and after its successful build. Legacy
checkouts with a tracked binary retain the commit-history comparison below.

A real bug shipped when the git-tracked ``crates/dag-ml-py/python/dag_ml/_dag_ml.abi3.so``
had been built at an old commit while the committed Rust sources kept advancing, so the
committed binary silently ran old numerics. This check fails the green gate when the
tracked ``.so``'s last commit predates the newest commit that touched the Rust sources
that compile into it.

mtime is unreliable across clones, so the authoritative signal is the git-commit-touch
time (``git log -1 --format=%ct -- <path>``): the binary's last-touch commit time vs the
max last-touch commit time over the Rust tree (core + py crate sources and their Cargo
manifests / lockfile). The standalone PyO3 lockfile owns release dependency resolution; workspace
lockfile changes and dev-only manifest tables cannot change the extension.
When the standalone lockfile is absent, the workspace lock remains guarded.
The mtime is reported only as informational context.

Exit codes:
  0  fresh, paired dirty Rust + dirty .so, OR skipped gracefully
  1  stale committed history, or dirty/untracked Rust with an unchanged .so

Run ``python3 scripts/check_so_freshness.py --self-test`` to exercise both branches.
"""

from __future__ import annotations

import re
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# Tracked extension binary, relative to the repo root.
SO_RELATIVE = "crates/dag-ml-py/python/dag_ml/_dag_ml.abi3.so"

# Rust sources that compile into the release .so: the py crate, its only path
# dependency (dag-ml-core), their Cargo manifests, and the workspace manifest +
# lockfile (except CLI-only package-record changes). Unit-test modules under
# src compile only for test harnesses and cannot change release extension bits.
RUST_DIRS = (
    "crates/dag-ml-core/src",
    "crates/dag-ml-results/src",
    "crates/dag-ml-py/src",
)
RUST_FILES = (
    "crates/dag-ml-core/Cargo.toml",
    "crates/dag-ml-results/Cargo.toml",
    "crates/dag-ml-py/Cargo.toml",
    "crates/dag-ml-py/Cargo.lock",
    "Cargo.toml",
    "Cargo.lock",
)
RUST_SUFFIX = ".rs"
TEST_ONLY_RUST_FILENAMES = {"tests.rs"}

NOTICE = "check_so_freshness:"


def source_fingerprints(repo: Path) -> dict[str, str]:
    """Hash the actual compiled Rust inputs, independently of Git timestamps."""
    return {
        name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
        for name in sorted(rust_paths(repo))
    }


def check_untracked_artifact(repo: Path, so_path: Path) -> int:
    """Require a measured successful wheel build for an ignored local extension."""
    receipt_path = Path(os.environ.get(
        "DAG_ML_SOURCE_EXTENSION_RECEIPT", str(repo / "target/python-source-build.json")
    ))
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        current = source_fingerprints(repo)
        if (
            receipt.get("schema") != "dag-ml.native-source-build.v1"
            or receipt.get("exit_code") != 0
            or not current
            or receipt.get("source_inputs_before") != current
            or receipt.get("source_inputs_after") != current
            or receipt.get("extension_sha256")
            != hashlib.sha256(so_path.read_bytes()).hexdigest()
        ):
            raise ValueError("source or native extension differs from its measured build")
        wheel = Path(receipt["wheel_path"])
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != receipt["wheel_sha256"]:
            raise ValueError("qualified wheel bytes changed")
        import zipfile
        with zipfile.ZipFile(wheel) as archive:
            native = [name for name in archive.namelist() if name.endswith(".so")]
            if len(native) != 1 or hashlib.sha256(archive.read(native[0])).hexdigest() != receipt["extension_sha256"]:
                raise ValueError("source extension does not match the qualified wheel")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(
            f"{NOTICE} STALE — ignored extension has no matching source-bound wheel build: {error}. "
            "Run scripts/build_python_source_artifact.py; do not commit the binary.",
            file=sys.stderr,
        )
        return 1
    print(f"{NOTICE} fresh — ignored extension matches its wheel and {len(current)} measured Rust inputs.")
    return 0


def rust_code_tokens(source: str) -> tuple[str, ...]:
    """Remove Rust comments, retaining literals and dereference expressions."""
    tokens: list[str] = []
    i = 0
    while i < len(source):
        if source[i].isspace():
            i += 1
            continue
        if source.startswith("//", i):
            end = source.find("\n", i)
            i = len(source) if end < 0 else end
            continue
        if source.startswith("/*", i):
            depth = 1
            i += 2
            while i < len(source) and depth:
                if source.startswith("/*", i):
                    depth += 1
                    i += 2
                elif source.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth:
                tokens.append("unterminated block comment")
            continue
        raw = re.match(r'(?:br|r)(#*)"', source[i:])
        if raw:
            end = source.find('"' + raw.group(1), i + raw.end())
            end = len(source) if end < 0 else end + 1 + len(raw.group(1))
            tokens.append(source[i:end])
            i = end
            continue
        if source[i] == '"' or source.startswith('b"', i):
            end = i + (2 if source[i] == "b" else 1)
            while end < len(source):
                if source[end] == "\\":
                    end += 2
                elif source[end] == '"':
                    end += 1
                    break
                else:
                    end += 1
            tokens.append(source[i:end])
            i = end
            continue
        character = re.match(r"'(?:\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\n])'", source[i:])
        word = re.match(r"[\w]+", source[i:])
        token = character or word
        end = i + token.end() if token else i + 1
        tokens.append(source[i:end])
        i = end
    return tuple(tokens)


def is_git_repo(repo: Path) -> bool:
    """Return True if ``repo`` is inside a git work tree."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return False
    return result.returncode == 0 and result.stdout.strip() == "true"


def last_commit_ts(repo: Path, relative: str) -> int | None:
    """Return the unix timestamp of the last commit that touched ``relative``.

    Returns None when the path has no commit history (untracked / never committed).
    """
    result = subprocess.run(
        ["git", "log", "-1", "--format=%ct", "--", relative],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    text = result.stdout.strip()
    if not text:
        return None
    return int(text)


def commits_after_ts(repo: Path, relative: str, ts: int) -> list[str]:
    """Return commits that touched ``relative`` after unix timestamp ``ts``."""
    result = subprocess.run(
        ["git", "log", "--format=%H %ct", "--", relative],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    commits: list[str] = []
    for line in result.stdout.splitlines():
        try:
            commit, raw_ct = line.split(maxsplit=1)
        except ValueError:
            continue
        try:
            commit_ts = int(raw_ct)
        except ValueError:
            continue
        if commit_ts > ts:
            commits.append(commit)
    return commits


def runtime_manifest(source: str) -> str:
    """Drop dev-dependency tables, which cannot compile into the extension."""
    sections = re.split(r"(?m)^(\[[^\[\]\n]+\][ \t]*(?:#.*)?\n)", source)
    result = [sections[0]]
    for index in range(1, len(sections), 2):
        header = sections[index].split("]", 1)[0][1:]
        if not re.search(r"(?:^|\.)dev-dependencies(?:\.|$)", header):
            result.extend(sections[index:index + 2])
    return "".join(result)


def rust_commit_requires_rebuild(repo: Path, commit: str, relative: str) -> bool:
    """Return True when a committed Rust diff is not comment/doc-only."""
    if relative == "Cargo.lock":
        # A CLI-only development dependency changes the workspace lockfile but
        # cannot alter the Python extension. Compare package records rather
        # than forcing a different .so byte sequence from the same PyO3 inputs.
        before = subprocess.run(
            ["git", "show", f"{commit}^:Cargo.lock"], cwd=repo,
            capture_output=True, text=True, check=False,
        )
        after = subprocess.run(
            ["git", "show", f"{commit}:Cargo.lock"], cwd=repo,
            capture_output=True, text=True, check=False,
        )
        if before.returncode == 0 and after.returncode == 0:
            def records(source: str) -> tuple[str, dict[tuple[str, str], str]]:
                sections = re.split(r"(?m)^\[\[package\]\]\s*\n", source)
                parsed: dict[tuple[str, str], str] = {}
                for section in sections[1:]:
                    name = re.search(r'(?m)^name = "([^"]+)"$', section)
                    version = re.search(r'(?m)^version = "([^"]+)"$', section)
                    if name is None or version is None:
                        return source, {}
                    parsed[(name.group(1), version.group(1))] = section
                return sections[0], parsed

            before_header, before_records = records(before.stdout)
            after_header, after_records = records(after.stdout)
            if before_records and after_records and before_header == after_header:
                changed = {
                    key for key in before_records.keys() | after_records.keys()
                    if before_records.get(key) != after_records.get(key)
                }
                if changed and all(name == "dag-ml-cli" for name, _version in changed):
                    return False
    if not relative.endswith((RUST_SUFFIX, "Cargo.toml")):
        return True
    before = subprocess.run(
        ["git", "show", f"{commit}^:{relative}"], cwd=repo,
        capture_output=True, text=True, check=False,
    )
    after = subprocess.run(
        ["git", "show", f"{commit}:{relative}"], cwd=repo,
        capture_output=True, text=True, check=False,
    )
    if before.returncode != 0 or after.returncode != 0:
        return True
    if relative.endswith("Cargo.toml"):
        return runtime_manifest(before.stdout) != runtime_manifest(after.stdout)
    return rust_code_tokens(before.stdout) != rust_code_tokens(after.stdout)


def rust_paths_requiring_rebuild_after(repo: Path, paths: list[str], so_ts: int) -> list[str]:
    """Return Rust paths with post-binary committed changes that can affect the binary."""
    stale: list[str] = []
    for relative in paths:
        commits = commits_after_ts(repo, relative, so_ts)
        if any(rust_commit_requires_rebuild(repo, commit, relative) for commit in commits):
            stale.append(relative)
    return stale


def rust_paths(repo: Path) -> list[str]:
    """Collect the Rust-source paths (relative, posix) that feed the binary."""
    paths: list[str] = []
    for directory in RUST_DIRS:
        root = repo / directory
        if not root.exists():
            continue
        for path in sorted(root.rglob(f"*{RUST_SUFFIX}")):
            if any(part in {"target", "__pycache__"} for part in path.parts):
                continue
            if path.name in TEST_ONLY_RUST_FILENAMES:
                continue
            paths.append(path.relative_to(repo).as_posix())
    for relative in RUST_FILES:
        # The excluded PyO3 workspace resolves its own lockfile. The root
        # lockfile belongs to cargo test/CLI, not the maturin release build.
        if relative == "Cargo.lock" and (repo / "crates/dag-ml-py/Cargo.lock").exists():
            continue
        if (repo / relative).exists():
            paths.append(relative)
    return paths


def dirty_paths(repo: Path, paths: list[str]) -> list[str]:
    """Return tracked modifications and untracked files under ``paths``."""

    if not paths:
        return []
    result = subprocess.run(
        [
            "git",
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            *paths,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    dirty: list[str] = []
    for line in result.stdout.splitlines():
        if len(line) < 4:
            continue
        relative = line[3:]
        if " -> " in relative:
            relative = relative.rsplit(" -> ", maxsplit=1)[1]
        if relative.endswith("Cargo.toml"):
            previous = subprocess.run(
                ["git", "show", f"HEAD:{relative}"], cwd=repo,
                capture_output=True, text=True, check=False,
            )
            current = repo / relative
            if (
                previous.returncode == 0
                and current.is_file()
                and runtime_manifest(previous.stdout) == runtime_manifest(current.read_text())
            ):
                continue
        dirty.append(relative)
    return dirty


def newest_rust_commit(repo: Path, paths: list[str]) -> tuple[int, str] | None:
    """Return (timestamp, path) of the most recently committed Rust source."""
    best: tuple[int, str] | None = None
    for relative in paths:
        ts = last_commit_ts(repo, relative)
        if ts is None:
            continue
        if best is None or ts > best[0]:
            best = (ts, relative)
    return best


def check(repo: Path) -> int:
    """Run the freshness check against ``repo``; return a process exit code."""
    so_path = repo / SO_RELATIVE
    if not so_path.exists():
        print(f"{NOTICE} skip — extension binary {SO_RELATIVE} not present.")
        return 0
    if not is_git_repo(repo):
        print(f"{NOTICE} skip — {repo} is not a git work tree.")
        return 0

    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", SO_RELATIVE],
        cwd=repo, capture_output=True, check=False,
    )
    if tracked.returncode != 0:
        return check_untracked_artifact(repo, so_path)

    so_ts = last_commit_ts(repo, SO_RELATIVE)
    if so_ts is None:
        print(f"{NOTICE} skip — {SO_RELATIVE} has no commit history (untracked?).")
        return 0

    paths = rust_paths(repo)
    dirty_rust = dirty_paths(repo, paths)
    dirty_so = bool(dirty_paths(repo, [SO_RELATIVE]))
    if dirty_rust and not dirty_so:
        listing = "\n".join(f"  - {path}" for path in dirty_rust)
        print(
            f"{NOTICE} STALE — compiled Rust inputs are dirty or untracked while "
            f"{SO_RELATIVE} is unchanged.\n"
            f"  Dirty Rust inputs:\n{listing}\n"
            "  Remediation: rebuild the tracked extension with `maturin develop --release`, "
            "then run a public source-tree import smoke.",
            file=sys.stderr,
        )
        return 1
    if dirty_rust and dirty_so:
        print(
            f"{NOTICE} paired dirty state — {len(dirty_rust)} compiled Rust input(s) and "
            f"{SO_RELATIVE} are modified; commit-time freshness is inapplicable. "
            "Require the public source-tree import smoke before accepting this worktree."
        )
        return 0

    newest = newest_rust_commit(repo, paths)
    if newest is None:
        print(f"{NOTICE} skip — no committed Rust sources found to compare against.")
        return 0

    rust_ts, rust_path = newest
    so_mtime = int(so_path.stat().st_mtime)
    if so_ts < rust_ts:
        newer = rust_paths_requiring_rebuild_after(repo, paths, so_ts)
        if not newer:
            print(
                f"{NOTICE} fresh — commits newer than {SO_RELATIVE} do not change its compiled inputs; "
                f"tracked .so ct={so_ts}, newest Rust ct={rust_ts}; checked {len(paths)} Rust path(s)."
            )
            return 0
        listing = "\n".join(f"  - {p}" for p in newer)
        print(
            f"{NOTICE} STALE — the committed extension binary is older than its Rust sources.\n"
            f"  tracked .so : {SO_RELATIVE} (last commit ct={so_ts}, mtime={so_mtime})\n"
            f"  newest Rust : {rust_path} (last commit ct={rust_ts})\n"
            f"  Rust files committed after the .so:\n{listing}\n"
            "  Remediation: rebuild + commit the .so via "
            "`maturin develop --release` (in crates/dag-ml-py), then `git add` the .so.",
            file=sys.stderr,
        )
        return 1

    print(
        f"{NOTICE} fresh — {SO_RELATIVE} (ct={so_ts}) is at/after the newest Rust source "
        f"{rust_path} (ct={rust_ts}); checked {len(paths)} Rust path(s)."
    )
    return 0


def self_test() -> int:
    """Exercise the comparison logic on a synthetic git repo (fresh + stale)."""
    import os
    import tempfile

    def git(repo: Path, *args: str, ts: int | None = None) -> None:
        env = dict(os.environ)
        env["GIT_AUTHOR_NAME"] = env["GIT_COMMITTER_NAME"] = "selftest"
        env["GIT_AUTHOR_EMAIL"] = env["GIT_COMMITTER_EMAIL"] = "selftest@example.com"
        if ts is not None:
            stamp = f"@{ts} +0000"
            env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = stamp
        subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)

    def scaffold(repo: Path) -> None:
        (repo / "crates/dag-ml-core/src").mkdir(parents=True)
        (repo / "crates/dag-ml-py/src").mkdir(parents=True)
        (repo / "crates/dag-ml-py/python/dag_ml").mkdir(parents=True)
        (repo / "crates/dag-ml-core/src/lib.rs").write_text("// core\n", encoding="utf-8")
        (repo / "crates/dag-ml-core/src/tests.rs").write_text("// tests\n", encoding="utf-8")
        (repo / "crates/dag-ml-py/src/lib.rs").write_text("// py\n", encoding="utf-8")
        for name in ("crates/dag-ml-core/Cargo.toml", "crates/dag-ml-py/Cargo.toml", "Cargo.toml"):
            (repo / name).write_text("# cargo\n", encoding="utf-8")
        (repo / "Cargo.lock").write_text("# lock\n", encoding="utf-8")
        (repo / SO_RELATIVE).write_bytes(b"\x7fELF binary")
        git(repo, "init", "-q")

    failures: list[str] = []

    # Dereferences and code after a block comment are compiled code, while
    # comment markers inside literals retain their exact bytes.
    for before, after, equal in [
        ("*out = 1;", "*out = 2;", False),
        ("/* before */ *out = 1;", "/* after */ *out = 1;", True),
        ("/* before */ *out = 1;", "/* after */ *out = 2;", False),
        ('r#"/* a */"#', 'r#"/* b */"#', False),
        ("/* a /* nested */ b */ fn x() {}", "fn x() {} // comment", True),
    ]:
        if (rust_code_tokens(before) == rust_code_tokens(after)) != equal:
            failures.append(f"Rust token comparison failed: {before!r}, {after!r}")
    if "crates/dag-ml-py/Cargo.lock" not in RUST_FILES:
        failures.append("standalone Python Cargo.lock must be a tracked build input")

    # Case 1: FRESH — .so committed last, so its commit time wins.
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        scaffold(repo)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "rust", ts=1_000_000)
        # Advance only the .so in a later commit.
        (repo / SO_RELATIVE).write_bytes(b"\x7fELF rebuilt")
        git(repo, "add", SO_RELATIVE)
        git(repo, "commit", "-q", "-m", "rebuild so", ts=2_000_000)
        code = check(repo)
        if code != 0:
            failures.append(f"FRESH case expected exit 0, got {code}")

    # Case 2: STALE — Rust advances after the .so's last commit.
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        scaffold(repo)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "initial with so", ts=1_000_000)
        # Advance compiled Rust source in a later commit; the .so stays at the old commit.
        (repo / "crates/dag-ml-core/src/lib.rs").write_text("pub fn changed() {}\n", encoding="utf-8")
        git(repo, "add", "crates/dag-ml-core/src/lib.rs")
        git(repo, "commit", "-q", "-m", "advance rust", ts=2_000_000)
        code = check(repo)
        if code != 1:
            failures.append(f"STALE case expected exit 1, got {code}")

    # Case 3: DIRTY — uncommitted Rust requires a paired rebuilt extension.
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        scaffold(repo)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "initial with so", ts=1_000_000)
        (repo / "crates/dag-ml-core/src/lib.rs").write_text(
            "pub fn dirty_change() {}\n", encoding="utf-8"
        )
        code = check(repo)
        if code != 1:
            failures.append(f"DIRTY Rust-only case expected exit 1, got {code}")
        (repo / SO_RELATIVE).write_bytes(b"\x7fELF dirty rebuild")
        code = check(repo)
        if code != 0:
            failures.append(f"DIRTY paired case expected exit 0, got {code}")

    # Case 4: a CLI-only lockfile dependency does not change PyO3 inputs.
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        scaffold(repo)
        lock = repo / "Cargo.lock"
        lock.write_text(
            'version = 4\n\n[[package]]\nname = "dag-ml-cli"\nversion = "1.0.0"\n'
            'dependencies = ["dag-ml-core"]\n\n[[package]]\nname = "dag-ml-core"\n'
            'version = "1.0.0"\n', encoding="utf-8",
        )
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "initial with so", ts=1_000_000)
        lock.write_text(lock.read_text().replace(
            'dependencies = ["dag-ml-core"]',
            'dependencies = ["dag-ml-core", "example-cli-dep"]',
        ))
        git(repo, "add", "Cargo.lock")
        git(repo, "commit", "-q", "-m", "CLI dev dependency", ts=2_000_000)
        if check(repo) != 0:
            failures.append("CLI-only Cargo.lock change expected exit 0")
        lock.write_text(lock.read_text().replace(
            'name = "dag-ml-core"\nversion = "1.0.0"',
            'name = "dag-ml-core"\nversion = "1.0.1"',
        ))
        git(repo, "add", "Cargo.lock")
        git(repo, "commit", "-q", "-m", "core dependency change", ts=3_000_000)
        if check(repo) != 1:
            failures.append("core Cargo.lock change expected exit 1")

    # Standalone maturin resolves this lockfile independently of the workspace.
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        scaffold(repo)
        lock = repo / "crates/dag-ml-py/Cargo.lock"
        lock.write_text('version = 4\n', encoding="utf-8")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "initial with standalone lock", ts=1_000_000)
        lock.write_text('version = 4\n# dependency revision\n', encoding="utf-8")
        git(repo, "add", "crates/dag-ml-py/Cargo.lock")
        git(repo, "commit", "-q", "-m", "standalone dependency change", ts=2_000_000)
        if check(repo) != 1:
            failures.append("standalone Cargo.lock change expected exit 1")

    # Dev-only changes leave the release binary identical; runtime changes
    # must still fail, both dirty and committed. The standalone lock stays
    # authoritative even when the root workspace lock changes independently.
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        scaffold(repo)
        manifest = repo / "crates/dag-ml-core/Cargo.toml"
        manifest.write_text('[dependencies]\nserde = "1"\n[dev-dependencies]\narchive = "0.4.0"\n')
        standalone = repo / "crates/dag-ml-py/Cargo.lock"
        standalone.write_text('version = 4\n')
        workspace = repo / "Cargo.lock"
        workspace.write_text('version = 4\n')
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "initial standalone build", ts=1_000_000)
        manifest.write_text(manifest.read_text().replace('0.4.0', '0.4.3'))
        workspace.write_text('version = 4\n# workspace test dependency changed\n')
        if check(repo) != 0:
            failures.append("dirty dev-only manifest and workspace lock expected exit 0")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "test dependency", ts=2_000_000)
        if check(repo) != 0:
            failures.append("committed dev-only manifest expected exit 0")
        manifest.write_text(manifest.read_text().replace('serde = "1"', 'serde = "2"'))
        if check(repo) != 1:
            failures.append("dirty runtime manifest expected exit 1")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "runtime dependency", ts=3_000_000)
        if check(repo) != 1:
            failures.append("committed runtime manifest expected exit 1")

    if failures:
        for line in failures:
            print(f"{NOTICE} self-test FAILED: {line}", file=sys.stderr)
        return 1
    print(f"{NOTICE} self-test passed (fresh -> exit 0, stale -> exit 1).")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    repo = Path(__file__).resolve().parents[1]
    return check(repo)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
