//! 100% offline integration tests for `owo-fetch` covering every security invariant,
//! streaming verification boundary, archive extraction attack, offline import, and CLI path.

use std::collections::HashMap;
use std::fs::{self, Permissions};
use std::io::{self, Cursor, Read, Write};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::Compression;
use flate2::write::GzEncoder;
use owo_core::{PRIVATE_DIR_MODE, PRIVATE_FILE_MODE};
use owo_fetch::cli::{Command, execute_command, parse_args};
use owo_fetch::error::{FetchError, FetchResult};
use owo_fetch::fs_ops::{
    STAGING_DIR_NAME, download_model, extract_verified_archive, hash_directory_tree,
    import_local_model, sha256_hex, verify_models_dir,
};
use owo_fetch::manifest::{ModelEntry, ModelFormat, ModelManifest, ModelRole};
use owo_fetch::paths::PathEnv;
use owo_fetch::transport::{ByteStreamSource, StreamResponse};
use tar::{Builder, EntryType, Header};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII test workspace inside OS private user temp dir (`0700`) that cleans up on drop.
struct TempWorkspace {
    root: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Result<Self, io::Error> {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("owo-fetch-it-{label}-{}-{seq}", std::process::id()));
        if let Err(err) = fs::remove_dir_all(&root)
            && err.kind() != io::ErrorKind::NotFound
        {
            return Err(err);
        }
        fs::create_dir_all(&root)?;
        fs::set_permissions(&root, Permissions::from_mode(PRIVATE_DIR_MODE))?;
        Ok(Self { root })
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.root)
            && err.kind() != io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-fetch test: failed to remove {}: {err}",
                self.root.display()
            );
        }
    }
}

struct MockTransport {
    routes: HashMap<String, (u16, Option<String>, Vec<u8>)>,
}

impl MockTransport {
    fn new() -> Self {
        Self {
            routes: HashMap::new(),
        }
    }

    fn with_ok(mut self, url: &str, bytes: Vec<u8>) -> Self {
        self.routes.insert(url.to_owned(), (200, None, bytes));
        self
    }

    fn with_redirect(mut self, url: &str, location: &str) -> Self {
        self.routes
            .insert(url.to_owned(), (302, Some(location.to_owned()), Vec::new()));
        self
    }
}

impl ByteStreamSource for MockTransport {
    fn get(&self, url: &str) -> FetchResult<StreamResponse> {
        let Some((status, location, bytes)) = self.routes.get(url) else {
            return Err(FetchError::HttpStatus {
                url: url.to_owned(),
                status: 404,
            });
        };
        Ok(StreamResponse {
            status: *status,
            location: location.clone(),
            content_length: Some(bytes.len() as u64),
            body: Box::new(Cursor::new(bytes.clone())),
        })
    }
}

/// Stream that emits `total_bytes` of `'X'` and records how many bytes the consumer actually read,
/// proving oversized streams abort immediately without draining the connection.
struct TrackingOversizeReader {
    remaining: u64,
    bytes_read: Arc<AtomicU64>,
}

impl Read for TrackingOversizeReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }
        let to_emit = (buf.len() as u64).min(self.remaining) as usize;
        buf[..to_emit].fill(b'X');
        self.remaining -= to_emit as u64;
        self.bytes_read.fetch_add(to_emit as u64, Ordering::Relaxed);
        Ok(to_emit)
    }
}

struct OversizeTransport {
    expected_url: String,
    stream_len: u64,
    bytes_read: Arc<AtomicU64>,
}

impl ByteStreamSource for OversizeTransport {
    fn get(&self, url: &str) -> FetchResult<StreamResponse> {
        if url != self.expected_url {
            return Err(FetchError::HttpStatus {
                url: url.to_owned(),
                status: 404,
            });
        }
        Ok(StreamResponse {
            status: 200,
            location: None,
            content_length: Some(self.stream_len),
            body: Box::new(TrackingOversizeReader {
                remaining: self.stream_len,
                bytes_read: Arc::clone(&self.bytes_read),
            }),
        })
    }
}

fn build_tar_gz_bytes(files: &[(&str, &[u8])]) -> Result<Vec<u8>, io::Error> {
    let gz_buf = Vec::new();
    let encoder = GzEncoder::new(gz_buf, Compression::default());
    let mut tar_builder = Builder::new(encoder);
    for &(rel_path, contents) in files {
        let mut header = Header::new_gnu();
        header.set_entry_type(EntryType::Regular);
        header.set_size(contents.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        tar_builder.append_data(&mut header, rel_path, contents)?;
    }
    let encoder = tar_builder.into_inner()?;
    encoder.finish()
}

fn make_single_file_manifest(payload: &[u8]) -> ModelManifest {
    let entry = ModelEntry {
        id: "qwen3-0.6b".to_owned(),
        display_name: "Qwen3 0.6B Test Fixture".to_owned(),
        role: ModelRole::Cleanup,
        format: ModelFormat::Safetensors,
        url: "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors".to_owned(),
        byte_size: payload.len() as u64,
        sha256: sha256_hex(payload),
        extracted_byte_size: None,
        extracted_sha256: None,
        license_spdx: "Apache-2.0".to_owned(),
        license_url: "https://www.apache.org/licenses/LICENSE-2.0".to_owned(),
        attribution: "Qwen3-0.6B by Alibaba Cloud Qwen Team (Apache-2.0).".to_owned(),
        optional: false,
    };
    ModelManifest {
        schema_version: 1,
        models: vec![entry],
    }
}

/// `.mlmodelc` fixture manifest; the embedded manifest ships no CoreML bundle yet.
fn mlmodelc_fixture_manifest() -> FetchResult<ModelManifest> {
    ModelManifest::parse_and_validate(
        r#"
schema_version = 1

[[models]]
id = "parakeet-tdt-0.6b-v2"
display_name = "Parakeet Fixture"
role = "asr"
format = "mlmodelc"
url = "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/parakeet.mlmodelc.tar.gz"
byte_size = 10
sha256 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
license_spdx = "CC-BY-4.0"
license_url = "https://creativecommons.org/licenses/by/4.0/"
attribution = "NVIDIA Corporation (CC-BY-4.0)"
optional = true
"#,
    )
}

fn assert_no_staging_leftovers(dest: &Path) -> TestResult {
    let staging = dest.join(STAGING_DIR_NAME);
    assert!(
        !staging.exists(),
        "staging directory `{}` should not remain after operation",
        staging.display()
    );
    for entry in fs::read_dir(dest)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        assert!(
            !name.ends_with(".part"),
            "unexpected leftover .part file `{name}` in `{}`",
            dest.display()
        );
    }
    Ok(())
}

#[test]
fn cli_list_plain_and_json_include_spdx_licenses_and_attributions() -> TestResult {
    let manifest = ModelManifest::embedded()?;
    let env = PathEnv::default();
    let transport = MockTransport::new();

    let plain = execute_command(parse_args(["--list"])?, &manifest, &env, &transport)?;
    assert!(plain.stdout.contains("qwen3-0.6b"));
    assert!(plain.stdout.contains("qwen3-1.7b"));
    assert!(plain.stdout.contains("Apache-2.0"));
    assert!(plain.stdout.contains("Alibaba Cloud Qwen Team"));
    assert!(plain.stdout.contains("parakeet-tdt-0.6b-v2"));
    assert!(plain.stdout.contains("CC-BY-4.0"));

    let json_out = execute_command(
        parse_args(["--list", "--json"])?,
        &manifest,
        &env,
        &transport,
    )?;
    let parsed: serde_json::Value = serde_json::from_str(&json_out.stdout)?;
    assert_eq!(parsed["schema_version"], 1);
    let models = parsed["models"]
        .as_array()
        .ok_or("models JSON field must be an array")?;
    assert_eq!(models.len(), 4);
    Ok(())
}

#[test]
fn download_single_file_happy_path_sets_0700_0600_and_leaves_no_part() -> TestResult {
    let ws = TempWorkspace::new("dl-single")?;
    let dest = ws.path().join("models");
    let payload = b"safetensors-deterministic-fixture-payload-0123456789";
    let manifest = make_single_file_manifest(payload);
    let url = manifest.models[0].url.clone();
    let transport = MockTransport::new().with_ok(&url, payload.to_vec());

    let report = download_model(&manifest, "qwen3-0.6b", &dest, &transport)?;
    assert_eq!(report.byte_size, payload.len() as u64);
    assert_eq!(report.sha256, sha256_hex(payload));
    assert!(!report.unpinned);

    let dest_mode = fs::symlink_metadata(&dest)?.permissions().mode() & 0o7777;
    assert_eq!(dest_mode, PRIVATE_DIR_MODE);
    let file_mode = fs::symlink_metadata(&report.installed_path)?
        .permissions()
        .mode()
        & 0o7777;
    assert_eq!(file_mode, PRIVATE_FILE_MODE);
    assert_eq!(fs::read(&report.installed_path)?, payload);
    assert_no_staging_leftovers(&dest)?;

    // --verify succeeds immediately against the downloaded directory.
    let verify = verify_models_dir(&manifest, &dest)?;
    assert_eq!(verify.models.len(), 1);
    Ok(())
}

#[test]
fn download_mlmodelc_tar_gz_via_cdn_redirect_extracts_verifies_and_replaces_atomically()
-> TestResult {
    let ws = TempWorkspace::new("dl-bundle")?;
    let dest = ws.path().join("models");

    // Build a reference extracted bundle on disk to compute its deterministic tree pin.
    let ref_bundle = ws.path().join("ref.mlmodelc");
    fs::create_dir_all(ref_bundle.join("weights"))?;
    fs::write(
        ref_bundle.join("model.mil"),
        b"program(1.3) { func main() {} }",
    )?;
    fs::write(ref_bundle.join("weights/weight.blob"), b"ane-fp16-weights")?;
    let (extracted_bytes, extracted_sha256) = hash_directory_tree(&ref_bundle, false)?;

    let tar_gz = build_tar_gz_bytes(&[
        ("./model.mil", b"program(1.3) { func main() {} }"),
        ("./weights/weight.blob", b"ane-fp16-weights"),
    ])?;

    let initial_url =
        "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/parakeet.mlmodelc.tar.gz";
    let cdn_url = "https://objects.githubusercontent.com/assets/parakeet.mlmodelc.tar.gz";

    let manifest = ModelManifest {
        schema_version: 1,
        models: vec![ModelEntry {
            id: "parakeet-tdt-0.6b-v2".to_owned(),
            display_name: "Parakeet Fixture".to_owned(),
            role: ModelRole::Asr,
            format: ModelFormat::Mlmodelc,
            url: initial_url.to_owned(),
            byte_size: tar_gz.len() as u64,
            sha256: sha256_hex(&tar_gz),
            extracted_byte_size: Some(extracted_bytes),
            extracted_sha256: Some(extracted_sha256.clone()),
            license_spdx: "CC-BY-4.0".to_owned(),
            license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
            attribution: "NVIDIA Corporation (CC-BY-4.0)".to_owned(),
            optional: false,
        }],
    };
    manifest.validate()?;

    let transport = MockTransport::new()
        .with_redirect(initial_url, cdn_url)
        .with_ok(cdn_url, tar_gz);

    let report = download_model(&manifest, "parakeet-tdt-0.6b-v2", &dest, &transport)?;
    assert_eq!(report.byte_size, extracted_bytes);
    assert_eq!(report.sha256, extracted_sha256);
    assert!(report.installed_path.is_dir());
    assert_no_staging_leftovers(&dest)?;

    // Permissions inside extracted bundle are strictly 0700 dirs and 0600 files.
    let bundle_mode = fs::symlink_metadata(&report.installed_path)?
        .permissions()
        .mode()
        & 0o7777;
    assert_eq!(bundle_mode, PRIVATE_DIR_MODE);
    let blob_mode = fs::symlink_metadata(report.installed_path.join("weights/weight.blob"))?
        .permissions()
        .mode()
        & 0o7777;
    assert_eq!(blob_mode, PRIVATE_FILE_MODE);

    // Re-downloading atomically replaces the existing bundle cleanly.
    let report2 = download_model(&manifest, "parakeet-tdt-0.6b-v2", &dest, &transport)?;
    assert_eq!(report2.sha256, extracted_sha256);
    assert_no_staging_leftovers(&dest)?;

    verify_models_dir(&manifest, &dest)?;
    Ok(())
}

#[test]
fn download_aborts_on_hash_mismatch_truncation_and_oversize_with_raii_cleanup() -> TestResult {
    let ws = TempWorkspace::new("dl-errors")?;
    let dest = ws.path().join("models");
    let expected_payload = vec![b'A'; 4096];
    let manifest = make_single_file_manifest(&expected_payload);
    let url = manifest.models[0].url.clone();

    // 1. SHA-256 mismatch (same byte count, corrupted byte).
    let mut corrupted = expected_payload.clone();
    corrupted[100] = b'B';
    let t_corrupt = MockTransport::new().with_ok(&url, corrupted);
    assert!(matches!(
        download_model(&manifest, "qwen3-0.6b", &dest, &t_corrupt),
        Err(FetchError::ChecksumMismatch { .. })
    ));
    assert!(!dest.join("qwen3-0.6b.safetensors").exists());
    assert_no_staging_leftovers(&dest)?;

    // 2. Truncated stream (short disconnect).
    let truncated = vec![b'A'; 1024];
    let t_short = MockTransport::new().with_ok(&url, truncated);
    assert!(matches!(
        download_model(&manifest, "qwen3-0.6b", &dest, &t_short),
        Err(FetchError::StreamTruncated {
            expected_bytes: 4096,
            observed_bytes: 1024,
            ..
        })
    ));
    assert!(!dest.join("qwen3-0.6b.safetensors").exists());
    assert_no_staging_leftovers(&dest)?;

    // 3. Oversized stream (10 MiB fake stream vs 4096 pinned bytes) aborts immediately on first chunk.
    let bytes_read = Arc::new(AtomicU64::new(0));
    let t_over = OversizeTransport {
        expected_url: url.clone(),
        stream_len: 10 * 1024 * 1024,
        bytes_read: Arc::clone(&bytes_read),
    };
    assert!(matches!(
        download_model(&manifest, "qwen3-0.6b", &dest, &t_over),
        Err(FetchError::StreamOversized {
            expected_bytes: 4096,
            ..
        })
    ));
    assert!(
        bytes_read.load(Ordering::Relaxed) <= 64 * 1024,
        "oversized stream must abort immediately without draining 10 MiB"
    );
    assert!(!dest.join("qwen3-0.6b.safetensors").exists());
    assert_no_staging_leftovers(&dest)?;
    Ok(())
}

#[test]
fn offline_import_supports_pinned_unpinned_and_unconditionally_bans_pickles() -> TestResult {
    let ws = TempWorkspace::new("import")?;
    let dest = ws.path().join("models");
    let pinned_bytes = b"exact-pinned-safetensors-bytes";
    let manifest = make_single_file_manifest(pinned_bytes);

    // 1. Pinned offline import happy path.
    let local_ok = ws.path().join("local.safetensors");
    fs::write(&local_ok, pinned_bytes)?;
    let report = import_local_model(&manifest, "qwen3-0.6b", &local_ok, &dest, false)?;
    assert!(!report.unpinned);
    assert!(report.trust_warning.is_none());
    assert_eq!(fs::read(&report.installed_path)?, pinned_bytes);
    assert_no_staging_leftovers(&dest)?;

    // 2. Hash mismatch fails closed without --allow-unpinned.
    let local_custom = ws.path().join("custom-weights.safetensors");
    fs::write(&local_custom, b"custom-user-finetuned-weights-v2")?;
    assert!(matches!(
        import_local_model(&manifest, "qwen3-0.6b", &local_custom, &dest, false),
        Err(FetchError::StreamOversized { .. }) | Err(FetchError::ChecksumMismatch { .. })
    ));

    // 3. Explicit --allow-unpinned succeeds with clear trust warning and 0600 permissions.
    let unpinned_report = import_local_model(&manifest, "qwen3-0.6b", &local_custom, &dest, true)?;
    assert!(unpinned_report.unpinned);
    assert!(unpinned_report.trust_warning.is_some());
    let mode = fs::symlink_metadata(&unpinned_report.installed_path)?
        .permissions()
        .mode()
        & 0o7777;
    assert_eq!(mode, PRIVATE_FILE_MODE);
    assert_no_staging_leftovers(&dest)?;

    // 4. Unconditional pickle hard-ban even when --allow-unpinned is set!
    for bad_name in [
        "weights.pt",
        "MODEL.PTH",
        "checkpoint.CKPT",
        "pytorch_model.BIN",
        "serialized.PKL",
        "legacy.pickle",
    ] {
        let bad_file = ws.path().join(bad_name);
        fs::write(&bad_file, b"pickle-payload")?;
        assert!(
            matches!(
                import_local_model(&manifest, "qwen3-0.6b", &bad_file, &dest, true),
                Err(FetchError::BannedPickleArtifact { .. })
            ),
            "expected `{bad_name}` to be unconditionally banned even with --allow-unpinned"
        );
    }

    // 5. Nested pickle inside .mlmodelc directory rejected even with --allow-unpinned.
    let bundle_manifest = mlmodelc_fixture_manifest()?;
    let poisoned_bundle = ws.path().join("poisoned.mlmodelc");
    fs::create_dir_all(poisoned_bundle.join("weights"))?;
    fs::write(poisoned_bundle.join("model.mil"), b"program(1.3) {}")?;
    fs::write(poisoned_bundle.join("weights/evil.BIN"), b"pickle")?;
    assert!(matches!(
        import_local_model(
            &bundle_manifest,
            "parakeet-tdt-0.6b-v2",
            &poisoned_bundle,
            &dest,
            true
        ),
        Err(FetchError::BannedPickleArtifact { .. })
    ));
    assert_no_staging_leftovers(&dest)?;
    Ok(())
}

#[test]
fn verify_detects_tampering_missing_required_symlinks_pickles_and_bad_permissions() -> TestResult {
    let ws = TempWorkspace::new("verify")?;
    let dest = ws.path().join("models");
    let payload = b"clean-model-bytes-for-verify";
    let mut manifest = make_single_file_manifest(payload);
    // Add an optional model that stays absent to verify optional models don't fail --verify.
    manifest.models.push(ModelEntry {
        id: "sortformer-diarizer".to_owned(),
        display_name: "Optional Diarizer".to_owned(),
        role: ModelRole::Diarizer,
        format: ModelFormat::Mlmodelc,
        url: "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/s.mlmodelc.tar.gz"
            .to_owned(),
        byte_size: 100,
        sha256: "a".repeat(64),
        extracted_byte_size: None,
        extracted_sha256: None,
        license_spdx: "CC-BY-4.0".to_owned(),
        license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
        attribution: "NVIDIA".to_owned(),
        optional: true,
    });

    // Empty private dir fails because required model is missing.
    fs::create_dir_all(&dest)?;
    fs::set_permissions(&dest, Permissions::from_mode(PRIVATE_DIR_MODE))?;
    assert!(matches!(
        verify_models_dir(&manifest, &dest),
        Err(FetchError::VerificationFailed { .. })
    ));

    // Import required model -> verify passes (optional model absent is OK).
    let src = ws.path().join("src.safetensors");
    fs::write(&src, payload)?;
    let installed = import_local_model(&manifest, "qwen3-0.6b", &src, &dest, false)?;
    verify_models_dir(&manifest, &dest)?;

    // Insecure file permission (0o644) fails verify.
    fs::set_permissions(&installed.installed_path, Permissions::from_mode(0o644))?;
    assert!(matches!(
        verify_models_dir(&manifest, &dest),
        Err(FetchError::VerificationFailed { .. })
    ));
    fs::set_permissions(
        &installed.installed_path,
        Permissions::from_mode(PRIVATE_FILE_MODE),
    )?;
    verify_models_dir(&manifest, &dest)?;

    // Planted pickle file inside dest fails verify.
    let stray_pickle = dest.join("rogue.pt");
    fs::write(&stray_pickle, b"bad")?;
    assert!(matches!(
        verify_models_dir(&manifest, &dest),
        Err(FetchError::VerificationFailed { .. })
    ));
    fs::remove_file(&stray_pickle)?;

    // Planted symlink inside dest fails verify.
    let stray_link = dest.join("escape-link");
    symlink(&src, &stray_link)?;
    assert!(matches!(
        verify_models_dir(&manifest, &dest),
        Err(FetchError::VerificationFailed { .. })
    ));
    fs::remove_file(&stray_link)?;

    // Tampered single byte fails verify.
    let mut tampered = payload.to_vec();
    tampered[0] ^= 0xFF;
    fs::write(&installed.installed_path, tampered)?;
    fs::set_permissions(
        &installed.installed_path,
        Permissions::from_mode(PRIVATE_FILE_MODE),
    )?;
    assert!(matches!(
        verify_models_dir(&manifest, &dest),
        Err(FetchError::VerificationFailed { .. })
    ));
    Ok(())
}

#[test]
fn archive_extraction_rejects_traversal_absolute_links_pickle_and_gzip_bomb() -> TestResult {
    let ws = TempWorkspace::new("archive-sec")?;

    // Helper to write a raw tar containing a crafted header (bypassing tar::Builder safety checks
    // by writing path bytes directly into the raw 512-byte header).
    let write_raw_tar = |filename: &str,
                         entry_path: &[u8],
                         entry_type: EntryType,
                         data: &[u8]|
     -> io::Result<PathBuf> {
        let p = ws.path().join(filename);
        let mut file = fs::File::create(&p)?;
        let mut header = Header::new_gnu();
        header.set_entry_type(entry_type);
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        let raw = header.as_mut_bytes();
        let copy_len = entry_path.len().min(100);
        raw[..copy_len].copy_from_slice(&entry_path[..copy_len]);
        header.set_cksum();
        file.write_all(header.as_bytes())?;
        file.write_all(data)?;
        let pad = (512 - (data.len() % 512)) % 512;
        if pad > 0 {
            file.write_all(&vec![0_u8; pad])?;
        }
        // End-of-archive two 512-byte zero blocks.
        file.write_all(&[0_u8; 1024])?;
        Ok(p)
    };

    let make_target = |name: &str| -> io::Result<PathBuf> {
        let dir = ws.path().join(name);
        fs::create_dir_all(&dir)?;
        fs::set_permissions(&dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;
        Ok(dir)
    };

    // 1. `..` traversal entry rejected.
    let tar_traversal = write_raw_tar(
        "traversal.tar",
        b"../escape.txt",
        EntryType::Regular,
        b"nope",
    )?;
    assert!(matches!(
        extract_verified_archive(&tar_traversal, false, &make_target("out1")?, 1024),
        Err(FetchError::UnsafeArchiveEntry { .. })
    ));

    // 2. Absolute path entry rejected.
    let tar_abs = write_raw_tar("abs.tar", b"/etc/evil", EntryType::Regular, b"nope")?;
    assert!(matches!(
        extract_verified_archive(&tar_abs, false, &make_target("out2")?, 1024),
        Err(FetchError::UnsafeArchiveEntry { .. })
    ));

    // 3. Symlink entry rejected.
    let tar_sym = write_raw_tar("sym.tar", b"link", EntryType::Symlink, b"")?;
    assert!(matches!(
        extract_verified_archive(&tar_sym, false, &make_target("out3")?, 1024),
        Err(FetchError::UnsafeArchiveEntry { .. })
    ));

    // 4. Hardlink entry rejected.
    let tar_hard = write_raw_tar("hard.tar", b"hardlink", EntryType::Link, b"")?;
    assert!(matches!(
        extract_verified_archive(&tar_hard, false, &make_target("out4")?, 1024),
        Err(FetchError::UnsafeArchiveEntry { .. })
    ));

    // 5. Pickle file nested inside archive rejected.
    let tar_pickle = write_raw_tar(
        "pickle.tar",
        b"weights/model.PT",
        EntryType::Regular,
        b"pickle",
    )?;
    assert!(matches!(
        extract_verified_archive(&tar_pickle, false, &make_target("out5")?, 1024),
        Err(FetchError::BannedPickleArtifact { .. })
    ));

    // 6. Gzip bomb exceeding extraction byte limit rejected immediately.
    let big_zero_payload = vec![0_u8; 256 * 1024];
    let bomb_gz = build_tar_gz_bytes(&[("weights/weight.blob", &big_zero_payload)])?;
    let bomb_path = ws.path().join("bomb.tar.gz");
    fs::write(&bomb_path, bomb_gz)?;
    assert!(matches!(
        extract_verified_archive(&bomb_path, true, &make_target("out6")?, 4096),
        Err(FetchError::ArchiveExtractionLimitExceeded { limit_bytes: 4096 })
    ));
    Ok(())
}

#[test]
fn cli_end_to_end_download_emits_ane_warning_when_dest_outside_xpc_container() -> TestResult {
    let ws = TempWorkspace::new("cli-ane")?;
    let dest = ws.path().join("outside-xpc");
    let payload = b"cli-download-fixture";
    let manifest = make_single_file_manifest(payload);
    let url = manifest.models[0].url.clone();
    let transport = MockTransport::new().with_ok(&url, payload.to_vec());
    let env = PathEnv {
        home_dir: Some(PathBuf::from("/var/empty/home-fixture")),
        models_dir_override: None,
        app_group_dir: None,
    };

    let cmd = Command::Download {
        model_id: "qwen3-0.6b".to_owned(),
        dest: Some(dest),
        json: true,
    };
    let out = execute_command(cmd, &manifest, &env, &transport)?;
    assert_eq!(out.warnings.len(), 1);
    assert!(out.warnings[0].contains("com.apple.aned.read-only"));
    let parsed: serde_json::Value = serde_json::from_str(&out.stdout)?;
    assert_eq!(parsed["model_id"], "qwen3-0.6b");
    assert_eq!(parsed["unpinned"], false);
    assert!(parsed["ane_sandbox_warning"].is_string());
    Ok(())
}

#[test]
fn trailing_slash_symlink_is_rejected_on_verify_and_import() -> TestResult {
    let ws = TempWorkspace::new("trailing-slash")?;
    let real_dir = ws.path().join("real-models");
    fs::create_dir_all(&real_dir)?;
    fs::set_permissions(&real_dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;

    let link_dir = ws.path().join("link-models");
    symlink(&real_dir, &link_dir)?;
    let link_with_slash = PathBuf::from(format!("{}/", link_dir.display()));

    let manifest = make_single_file_manifest(b"payload");
    assert!(matches!(
        verify_models_dir(&manifest, &link_with_slash),
        Err(FetchError::Core(owo_core::OwoError::SymlinkRejected { .. }))
    ));

    let bundle_manifest = mlmodelc_fixture_manifest()?;
    let dest = ws.path().join("dest-models");
    assert!(matches!(
        import_local_model(
            &bundle_manifest,
            "parakeet-tdt-0.6b-v2",
            &link_with_slash,
            &dest,
            true
        ),
        Err(FetchError::Core(owo_core::OwoError::SymlinkRejected { .. }))
    ));
    Ok(())
}

#[test]
fn mlx_bundle_import_and_verify_enforces_required_files() -> TestResult {
    let ws = TempWorkspace::new("mlx-bundle")?;
    let dest = ws.path().join("models");

    let valid_src = ws.path().join("qwen3-src");
    fs::create_dir_all(&valid_src)?;
    fs::write(valid_src.join("config.json"), b"{\"vocab_size\":151936}")?;
    fs::write(valid_src.join("model.safetensors"), b"fake-weights-bytes")?;
    fs::write(
        valid_src.join("tokenizer.json"),
        b"{\"model\":{\"vocab\":{}}}",
    )?;

    let (tree_bytes, tree_sha) = hash_directory_tree(&valid_src, false)?;
    let manifest = ModelManifest {
        schema_version: 1,
        models: vec![ModelEntry {
            id: "qwen3-0.6b-mlx".to_owned(),
            display_name: "Qwen3 0.6B MLX Bundle".to_owned(),
            role: ModelRole::Cleanup,
            format: ModelFormat::MlxBundle,
            url: "https://github.com/OwO-Workshop/owo-speak/releases/download/models-v0.1.0/qwen3-0.6b-mlx.tar.gz".to_owned(),
            byte_size: tree_bytes,
            sha256: tree_sha.clone(),
            extracted_byte_size: Some(tree_bytes),
            extracted_sha256: Some(tree_sha),
            license_spdx: "Apache-2.0".to_owned(),
            license_url: "https://www.apache.org/licenses/LICENSE-2.0".to_owned(),
            attribution: "Qwen3-0.6B (Apache-2.0).".to_owned(),
            optional: false,
        }],
    };
    manifest.validate()?;

    let report = import_local_model(&manifest, "qwen3-0.6b-mlx", &valid_src, &dest, false)?;
    assert_eq!(
        report.installed_path,
        fs::canonicalize(&dest)?.join("qwen3-0.6b-mlx")
    );
    let verify = verify_models_dir(&manifest, &dest)?;
    assert_eq!(verify.models.len(), 1);

    // Removing tokenizer.json fails verification closed.
    fs::remove_file(dest.join("qwen3-0.6b-mlx").join("tokenizer.json"))?;
    assert!(matches!(
        verify_models_dir(&manifest, &dest),
        Err(FetchError::VerificationFailed { .. })
    ));

    // Importing an incomplete MLX directory (missing tokenizer.json) fails closed.
    let bad_src = ws.path().join("bad-mlx");
    fs::create_dir_all(&bad_src)?;
    fs::write(bad_src.join("config.json"), b"{}")?;
    fs::write(bad_src.join("model.safetensors"), b"bytes")?;
    let dest2 = ws.path().join("models2");
    assert!(matches!(
        import_local_model(&manifest, "qwen3-0.6b-mlx", &bad_src, &dest2, true),
        Err(FetchError::InvalidDestination { .. })
    ));

    // CoreML binary blobs (`coremldata.bin`) must NOT be permitted inside an MLX bundle.
    let poisoned_mlx = ws.path().join("poisoned-mlx");
    fs::create_dir_all(&poisoned_mlx)?;
    fs::write(poisoned_mlx.join("config.json"), b"{}")?;
    fs::write(poisoned_mlx.join("model.safetensors"), b"bytes")?;
    fs::write(poisoned_mlx.join("tokenizer.json"), b"{}")?;
    fs::write(poisoned_mlx.join("coremldata.bin"), b"not-allowed-in-mlx")?;
    assert!(matches!(
        import_local_model(&manifest, "qwen3-0.6b-mlx", &poisoned_mlx, &dest2, true),
        Err(FetchError::BannedPickleArtifact { .. })
    ));
    Ok(())
}

#[test]
fn mlmodelc_archive_allows_coreml_binary_blobs_and_still_bans_pickle() -> TestResult {
    let ws = TempWorkspace::new("mlmodelc-blobs")?;
    let dest = ws.path().join("models");

    // Build a realistic nested Parakeet `.mlmodelc` bundle containing `coremldata.bin` + `weight.bin`.
    let src_bundle = ws.path().join("parakeet-src.mlmodelc");
    fs::create_dir_all(src_bundle.join("encoder.mlmodelc/weights"))?;
    fs::write(
        src_bundle.join("coremldata.bin"),
        b"compiled-coreml-program",
    )?;
    fs::write(
        src_bundle.join("encoder.mlmodelc/coremldata.bin"),
        b"encoder-coreml-data",
    )?;
    fs::write(
        src_bundle.join("encoder.mlmodelc/weights/weight.bin"),
        b"encoder-weight-blob",
    )?;

    let (tree_bytes, tree_sha) = hash_directory_tree(&src_bundle, false)?;
    let archive_bytes = build_tar_gz_bytes(&[
        ("coremldata.bin", b"compiled-coreml-program" as &[u8]),
        ("encoder.mlmodelc/coremldata.bin", b"encoder-coreml-data"),
        (
            "encoder.mlmodelc/weights/weight.bin",
            b"encoder-weight-blob",
        ),
    ])?;
    let archive_sha = sha256_hex(&archive_bytes);
    let url = "https://github.com/OwO-Workshop/owo-speak/releases/download/models-v0.1.0/parakeet-tdt-0.6b-v2.mlmodelc.tar.gz";

    let manifest = ModelManifest {
        schema_version: 1,
        models: vec![ModelEntry {
            id: "parakeet-tdt-0.6b-v2".to_owned(),
            display_name: "Parakeet TDT 0.6B v2".to_owned(),
            role: ModelRole::Asr,
            format: ModelFormat::Mlmodelc,
            url: url.to_owned(),
            byte_size: archive_bytes.len() as u64,
            sha256: archive_sha,
            extracted_byte_size: Some(tree_bytes),
            extracted_sha256: Some(tree_sha),
            license_spdx: "CC-BY-4.0".to_owned(),
            license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
            attribution: "NVIDIA (CC-BY-4.0).".to_owned(),
            optional: false,
        }],
    };
    manifest.validate()?;

    let transport = MockTransport::new().with_ok(url, archive_bytes);
    let report = download_model(&manifest, "parakeet-tdt-0.6b-v2", &dest, &transport)?;
    assert_eq!(
        report.installed_path,
        fs::canonicalize(&dest)?.join("parakeet-tdt-0.6b-v2.mlmodelc")
    );
    let verify = verify_models_dir(&manifest, &dest)?;
    assert_eq!(verify.models.len(), 1);

    // Non-allowlisted `.bin` or `.pkl` inside a `.mlmodelc` archive must still fail closed.
    for bad_name in ["pytorch_model.bin", "weights/evil.pkl", "model.pt"] {
        let bad_archive = build_tar_gz_bytes(&[
            ("coremldata.bin", b"compiled-coreml-program" as &[u8]),
            (bad_name, b"pickle-payload"),
        ])?;
        let bad_manifest = ModelManifest {
            schema_version: 1,
            models: vec![ModelEntry {
                id: "parakeet-tdt-0.6b-v2".to_owned(),
                display_name: "Parakeet Bad".to_owned(),
                role: ModelRole::Asr,
                format: ModelFormat::Mlmodelc,
                url: url.to_owned(),
                byte_size: bad_archive.len() as u64,
                sha256: sha256_hex(&bad_archive),
                extracted_byte_size: None,
                extracted_sha256: None,
                license_spdx: "CC-BY-4.0".to_owned(),
                license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                attribution: "NVIDIA (CC-BY-4.0).".to_owned(),
                optional: false,
            }],
        };
        let dest_bad = ws
            .path()
            .join(format!("bad-{}", bad_name.replace('/', "_")));
        let t_bad = MockTransport::new().with_ok(url, bad_archive);
        assert!(
            matches!(
                download_model(&bad_manifest, "parakeet-tdt-0.6b-v2", &dest_bad, &t_bad),
                Err(FetchError::BannedPickleArtifact { .. })
            ),
            "expected `{bad_name}` inside .mlmodelc archive to be rejected"
        );
    }
    Ok(())
}
