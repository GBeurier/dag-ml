use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn dag_ml_library() -> &'static Path {
    static LIBRARY: std::sync::LazyLock<PathBuf> = std::sync::LazyLock::new(|| {
        let exe = std::env::current_exe().expect("current test executable");
        let dir = exe.parent().expect("test executable directory");
        // Older Cargo puts the test and its cdylib side by side in deps.
        let sibling = dir.join(format!("{DLL_PREFIX}dag_ml_capi{DLL_SUFFIX}"));
        if sibling.is_file() {
            return sibling;
        }
        // Newer Cargo uses distinct unit hashes. Ask Cargo for the selected artifact
        // once, rather than picking a possibly stale sibling unit from the cache.
        build_dynamic_library(Path::new(env!("CARGO_MANIFEST_DIR")), "dag-ml-capi")
    });
    &LIBRARY
}

pub fn build_dynamic_library(root: &Path, package: &str) -> PathBuf {
    let mut cargo = Command::new(env!("CARGO"));
    cargo.current_dir(root).args([
        "build",
        "--lib",
        "-p",
        package,
        "--message-format=json-render-diagnostics",
    ]);
    if package == "dag-ml-capi" {
        if !cfg!(feature = "default") {
            cargo.arg("--no-default-features");
        }
        let target = Path::new(env!("CARGO_TARGET_TMPDIR")).parent().unwrap();
        let workspace_target = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("../../target"));
        // CARGO_TARGET_TMPDIR is <target>[/<triple>]/tmp, even with a custom target dir.
        if target.parent() == workspace_target.canonicalize().ok().as_deref() {
            cargo.arg("--target").arg(target.file_name().unwrap());
        } else {
            cargo.arg("--target-dir").arg(target);
        }
        let exe = std::env::current_exe().unwrap();
        let profile = exe
            .strip_prefix(target)
            .ok()
            .and_then(|path| path.iter().next())
            .and_then(|name| name.to_str());
        cargo.arg("--profile").arg(match profile {
            Some("debug") => "test",
            None if cfg!(debug_assertions) => "test",
            None => "release",
            Some(name) => name,
        });
    }
    let build = cargo.output().expect("run cargo build for C conformance");
    assert!(
        build.status.success(),
        "{package} cargo build failed\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    reported_cdylib(&build.stdout, &package.replace('-', "_"))
        .unwrap_or_else(|| panic!("Cargo did not report a cdylib for {package}"))
}

pub fn reported_cdylib(messages: &[u8], crate_name: &str) -> Option<PathBuf> {
    let name = format!("{DLL_PREFIX}{crate_name}{DLL_SUFFIX}");
    for message in serde_json::Deserializer::from_slice(messages).into_iter::<serde_json::Value>() {
        let event = message.expect("Cargo JSON message");
        if event["reason"] == "compiler-artifact" && event["target"]["name"] == crate_name {
            return event["filenames"]
                .as_array()?
                .iter()
                .filter_map(|file| file.as_str())
                .map(PathBuf::from)
                .find(|path| path.ends_with(&name));
        }
    }
    None
}
