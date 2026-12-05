//! TDD security tests for `.mlmodelc` bundle validation: `com.apple.aned.read-only`
//! approved container roots, `..` traversal rejection, symlink rejection, and anti-pickle checks.

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use owo_asr::{ApprovedModelRoot, AsrError, ModelBundleLimits, validate_mlmodelc_bundle};

/// Per-process counter that keeps every [`TempTestDir`] path unique across parallel tests.
static NEXT_TEST_DIR_ID: AtomicU64 = AtomicU64::new(1);

/// Fresh isolated test directory under Cargo's target tmpdir (never `/tmp`), removed on drop.
struct TempTestDir {
    /// The directory; removed on drop.
    path: PathBuf,
}

impl TempTestDir {
    /// Creates `owo-asr-model-path-<label>-<pid>-<n>` under `CARGO_TARGET_TMPDIR`, replacing any
    /// leftover from an earlier run. Fails with the underlying I/O error.
    fn new(label: &str) -> Result<Self, std::io::Error> {
        let id = NEXT_TEST_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let path = base.join(format!(
            "owo-asr-model-path-{label}-{}-{id}",
            std::process::id()
        ));
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-asr test: failed to remove {}: {err}",
                self.path.display()
            );
        }
    }
}

/// Writes a minimal three-file compiled bundle at `dir`: `metadata.json`, `model.mil`, and
/// `weights/weight.bin`. Fails with the underlying I/O error.
fn create_valid_mlmodelc(dir: &Path) -> Result<(), std::io::Error> {
    fs::create_dir_all(dir.join("weights"))?;
    fs::write(dir.join("metadata.json"), b"{\"format\":\"mlprogram\"}")?;
    fs::write(dir.join("model.mil"), b"program(1.3) {}")?;
    fs::write(dir.join("weights").join("weight.bin"), b"MILWEIGHTDATA001")?;
    Ok(())
}

#[test]
fn valid_mlmodelc_inside_approved_root_passes_and_canonicalizes()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = TempTestDir::new("valid")?;
    let xpc_lib_root = tmp
        .path()
        .join("Library")
        .join("Application Support")
        .join("models");
    let bundle_dir = xpc_lib_root.join("parakeet-tdt").join("encoder.mlmodelc");
    create_valid_mlmodelc(&bundle_dir)?;

    let approved = ApprovedModelRoot::XpcContainerLibrary(xpc_lib_root.clone());
    let validated = validate_mlmodelc_bundle(
        &approved,
        Path::new("parakeet-tdt/encoder.mlmodelc"),
        &ModelBundleLimits::default(),
    )?;

    assert_eq!(validated.canonical_path, fs::canonicalize(&bundle_dir)?);
    assert_eq!(validated.file_count, 3);
    assert!(validated.total_bytes > 0);
    Ok(())
}

#[test]
fn rejects_dot_dot_traversal_and_non_mlmodelc_extensions() -> Result<(), Box<dyn std::error::Error>>
{
    let tmp = TempTestDir::new("traversal")?;
    let root = tmp.path().join("Library").join("models");
    fs::create_dir_all(&root)?;
    let escaped = tmp.path().join("escaped.mlmodelc");
    create_valid_mlmodelc(&escaped)?;

    let approved = ApprovedModelRoot::XpcContainerLibrary(root.clone());
    let err = validate_mlmodelc_bundle(
        &approved,
        Path::new("../escaped.mlmodelc"),
        &ModelBundleLimits::default(),
    );
    assert!(matches!(err, Err(AsrError::InvalidModelPath { .. })));

    // An uncompiled `.mlpackage` would need `MLModel.compileModel`, which writes into `/tmp`.
    let mlpackage = root.join("raw.mlpackage");
    create_valid_mlmodelc(&mlpackage)?;
    let err_pkg = validate_mlmodelc_bundle(
        &approved,
        Path::new("raw.mlpackage"),
        &ModelBundleLimits::default(),
    );
    assert!(matches!(err_pkg, Err(AsrError::InvalidModelPath { .. })));

    // `/tmp` is outside every root the ANE's `com.apple.aned.read-only` sandbox can read.
    let tmp_root = ApprovedModelRoot::SecurityScopedDirectory(PathBuf::from("/tmp"));
    let err_tmp = validate_mlmodelc_bundle(
        &tmp_root,
        Path::new("encoder.mlmodelc"),
        &ModelBundleLimits::default(),
    );
    assert!(matches!(err_tmp, Err(AsrError::InvalidModelPath { .. })));
    Ok(())
}

#[test]
fn rejects_symlinks_at_bundle_or_nested_weight_file() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = TempTestDir::new("symlink")?;
    let root = tmp.path().join("Library").join("models");
    let outside = tmp.path().join("outside.mlmodelc");
    create_valid_mlmodelc(&outside)?;
    fs::create_dir_all(&root)?;

    let link_bundle = root.join("linked.mlmodelc");
    symlink(&outside, &link_bundle)?;

    let approved = ApprovedModelRoot::XpcContainerLibrary(root.clone());
    let err = validate_mlmodelc_bundle(
        &approved,
        Path::new("linked.mlmodelc"),
        &ModelBundleLimits::default(),
    );
    assert!(matches!(err, Err(AsrError::InvalidModelPath { .. })));

    let real_bundle = root.join("nested-link.mlmodelc");
    create_valid_mlmodelc(&real_bundle)?;
    let secret_file = tmp.path().join("outside-file.txt");
    fs::write(&secret_file, b"outside")?;
    symlink(&secret_file, real_bundle.join("evil.bin"))?;

    let err_nested = validate_mlmodelc_bundle(
        &approved,
        Path::new("nested-link.mlmodelc"),
        &ModelBundleLimits::default(),
    );
    assert!(matches!(err_nested, Err(AsrError::InvalidModelPath { .. })));
    Ok(())
}

#[test]
fn rejects_pickle_artifacts_and_exceeded_bundle_limits() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = TempTestDir::new("pickle")?;
    let root = tmp.path().join("Documents").join("models");
    let bundle = root.join("bad.mlmodelc");
    create_valid_mlmodelc(&bundle)?;
    fs::write(bundle.join("payload.pkl"), b"\x80\x04dummy")?;

    let approved = ApprovedModelRoot::XpcContainerDocuments(root.clone());
    let err = validate_mlmodelc_bundle(
        &approved,
        Path::new("bad.mlmodelc"),
        &ModelBundleLimits::default(),
    );
    assert!(matches!(err, Err(AsrError::InvalidModelPath { .. })));

    let clean = root.join("bounded.mlmodelc");
    create_valid_mlmodelc(&clean)?;
    let tiny_limits = ModelBundleLimits {
        max_files: 2,
        max_depth: 4,
        max_total_bytes: 1024 * 1024,
    };
    let err_limit =
        validate_mlmodelc_bundle(&approved, Path::new("bounded.mlmodelc"), &tiny_limits);
    assert!(matches!(err_limit, Err(AsrError::InvalidModelPath { .. })));
    Ok(())
}
