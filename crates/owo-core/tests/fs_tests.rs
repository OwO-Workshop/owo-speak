//! TDD tests for `owo_core::fs` fail-closed filesystem primitives.

use std::ffi::CString;
use std::fs::{self, Permissions};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use owo_core::{
    OwoError, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, StagedPrivateFile, atomic_write_private,
    ensure_private_dir, read_bounded_private, validate_safe_subpath,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII test workspace directory under Cargo's target tmpdir (never `/tmp`).
struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&base)?;
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = base.join(format!("owo-fs-{label}-{pid}-{id}"));
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        fs::set_permissions(&path, Permissions::from_mode(PRIVATE_DIR_MODE))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        if let Err(err) = fs::set_permissions(&self.path, Permissions::from_mode(0o700))
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-core test: failed to restore permissions on {}: {err}",
                self.path.display()
            );
        }
        if let Err(err) = fs::remove_dir_all(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-core test: failed to remove {}: {err}",
                self.path.display()
            );
        }
    }
}

#[test]
fn ensure_private_dir_creates_0700_and_rejects_symlinks_traversal_and_group_world_writable()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("ensure")?;
    let nested = fixture.path().join("private/transcripts");
    let created = ensure_private_dir(&nested)?;
    let mode = fs::symlink_metadata(&created)?.permissions().mode() & 0o777;
    assert_eq!(mode, PRIVATE_DIR_MODE);

    // Group-writable (0o720) must fail closed.
    let group_writable = fixture.path().join("group-writable");
    fs::create_dir(&group_writable)?;
    fs::set_permissions(&group_writable, Permissions::from_mode(0o720))?;
    assert!(matches!(
        ensure_private_dir(&group_writable),
        Err(OwoError::InsecurePermissions { mode: 0o720, .. })
    ));

    // World-writable (0o702) must fail closed.
    let world_writable = fixture.path().join("world-writable");
    fs::create_dir(&world_writable)?;
    fs::set_permissions(&world_writable, Permissions::from_mode(0o702))?;
    assert!(matches!(
        ensure_private_dir(&world_writable),
        Err(OwoError::InsecurePermissions { mode: 0o702, .. })
    ));

    // Symlink target (with and without trailing slash) and symlink ancestor must be rejected.
    let link = fixture.path().join("symlink-dir");
    symlink(&created, &link)?;
    assert!(matches!(
        ensure_private_dir(&link),
        Err(OwoError::SymlinkRejected { .. })
    ));
    let link_with_slash = PathBuf::from(format!("{}/", link.display()));
    assert!(matches!(
        ensure_private_dir(&link_with_slash),
        Err(OwoError::SymlinkRejected { .. })
    ));
    assert!(matches!(
        ensure_private_dir(&link.join("child")),
        Err(OwoError::SymlinkRejected { .. })
    ));

    // Traversal `..` must be rejected before touching the filesystem.
    assert!(matches!(
        ensure_private_dir(&fixture.path().join("missing/../target")),
        Err(OwoError::UnsafePath { .. })
    ));
    assert!(!fixture.path().join("missing").exists());
    Ok(())
}

#[test]
fn validate_safe_subpath_rejects_traversal_nul_control_and_symlink_escapes()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("subpath")?;
    let root = ensure_private_dir(&fixture.path().join("root"))?;
    let outside = ensure_private_dir(&fixture.path().join("outside"))?;

    let good = validate_safe_subpath(&root, Path::new("records/rec_01.owot"))?;
    assert!(good.starts_with(&root));

    assert!(matches!(
        validate_safe_subpath(&root, Path::new("../outside/secret")),
        Err(OwoError::UnsafePath { .. })
    ));

    assert!(matches!(
        validate_safe_subpath(&root, Path::new("a/../../outside")),
        Err(OwoError::UnsafePath { .. })
    ));

    assert!(matches!(
        validate_safe_subpath(&root, Path::new("bad\0name.owot")),
        Err(OwoError::UnsafePath { .. })
    ));

    assert!(matches!(
        validate_safe_subpath(&root, Path::new("bad\nname.owot")),
        Err(OwoError::UnsafePath { .. })
    ));

    assert!(matches!(
        validate_safe_subpath(&root, Path::new("/etc/passwd")),
        Err(OwoError::UnsafePath { .. })
    ));

    let escape_link = root.join("escape");
    symlink(&outside, &escape_link)?;
    assert!(matches!(
        validate_safe_subpath(&root, Path::new("escape/file.owot")),
        Err(OwoError::SymlinkRejected { .. })
    ));
    Ok(())
}

#[test]
fn atomic_write_private_enforces_0600_checks_before_effects_and_cleans_up()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("atomic")?;

    // Checks before effects (`PROG-064`): bad filename must not create missing `dir`.
    let uncreated = fixture.path().join("should-not-exist");
    assert!(matches!(
        atomic_write_private(&uncreated, "../escape", b"nope"),
        Err(OwoError::UnsafePath { .. })
    ));
    assert!(!uncreated.exists());

    let dir = ensure_private_dir(&fixture.path().join("store"))?;

    let payload = b"encrypted-envelope-bytes";
    let written = atomic_write_private(&dir, "rec_01.owot", payload)?;
    let meta = fs::symlink_metadata(&written)?;
    assert_eq!(meta.permissions().mode() & 0o777, PRIVATE_FILE_MODE);
    assert_eq!(fs::read(&written)?, payload);

    // Overwrite atomically and confirm no stale temp files remain.
    let updated = b"updated-envelope-bytes";
    atomic_write_private(&dir, "rec_01.owot", updated)?;
    assert_eq!(fs::read(&written)?, updated);
    let entries: Vec<_> = fs::read_dir(&dir)?.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(entries.len(), 1);

    // Explicit RAII drop guard: staged temp file lives inside `dir` (not `/tmp`) and is removed on drop.
    let staged = StagedPrivateFile::create(&dir)?;
    let temp_path = staged
        .temp_path()
        .ok_or("expected staged temp path")?
        .to_path_buf();
    assert!(temp_path.starts_with(&dir));
    assert!(!temp_path.starts_with(Path::new("/tmp")));
    assert_eq!(
        fs::symlink_metadata(&temp_path)?.permissions().mode() & 0o777,
        PRIVATE_FILE_MODE
    );
    drop(staged);
    assert!(!temp_path.exists());

    // Failure path: rename onto an existing directory fails with exact `OwoError::Io` and leaves
    // `blocking_dir` intact and zero stale temp files.
    let blocking_dir = dir.join("already-a-dir");
    fs::create_dir(&blocking_dir)?;
    fs::set_permissions(&blocking_dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;
    assert!(matches!(
        atomic_write_private(&dir, "already-a-dir", b"nope"),
        Err(OwoError::Io {
            context: "atomic rename of staged private file",
            ..
        })
    ));
    assert!(blocking_dir.is_dir());

    let leftover_temps: Vec<_> = fs::read_dir(&dir)?
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".owo-tmp-"))
        .collect();
    assert!(leftover_temps.is_empty());
    Ok(())
}

#[test]
fn read_bounded_private_enforces_size_permissions_symlink_and_fifo_refusal()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("read")?;
    let dir = ensure_private_dir(&fixture.path().join("store"))?;
    let data = b"0123456789";
    atomic_write_private(&dir, "small.bin", data)?;

    // Exact boundary and `u64::MAX` succeed; one byte smaller fails closed.
    let exact = read_bounded_private(&dir, Path::new("small.bin"), data.len() as u64)?;
    assert_eq!(exact, data);
    let max_ok = read_bounded_private(&dir, Path::new("small.bin"), u64::MAX)?;
    assert_eq!(max_ok, data);

    assert!(matches!(
        read_bounded_private(&dir, Path::new("small.bin"), (data.len() - 1) as u64),
        Err(OwoError::PayloadTooLarge {
            actual_bytes: 10,
            max_bytes: 9,
        })
    ));

    // Leaf symlink and intermediate directory symlink must both be refused.
    let link = dir.join("alias.bin");
    symlink(dir.join("small.bin"), &link)?;
    assert!(matches!(
        read_bounded_private(&dir, Path::new("alias.bin"), 64),
        Err(OwoError::SymlinkRejected { .. })
    ));

    let outside = ensure_private_dir(&fixture.path().join("outside"))?;
    atomic_write_private(&outside, "secret.bin", b"secret")?;
    symlink(&outside, dir.join("sub-link"))?;
    assert!(matches!(
        read_bounded_private(&dir, Path::new("sub-link/secret.bin"), 64),
        Err(OwoError::SymlinkRejected { .. })
    ));

    // World-readable private file (0o644) must be refused.
    let loose = dir.join("loose.bin");
    fs::write(&loose, b"secret")?;
    fs::set_permissions(&loose, Permissions::from_mode(0o644))?;
    assert!(matches!(
        read_bounded_private(&dir, Path::new("loose.bin"), 64),
        Err(OwoError::InsecurePermissions { mode: 0o644, .. })
    ));

    // FIFO named pipe must be rejected immediately without blocking (`O_NONBLOCK`).
    let fifo_path = dir.join("trap.fifo");
    let c_fifo = CString::new(fifo_path.as_os_str().as_bytes())?;
    // SAFETY: `c_fifo` is a valid NUL-terminated path inside our owned test directory.
    let mkfifo_rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), PRIVATE_FILE_MODE as libc::mode_t) };
    assert_eq!(mkfifo_rc, 0);
    assert!(matches!(
        read_bounded_private(&dir, Path::new("trap.fifo"), 64),
        Err(OwoError::UnsafePath { .. })
    ));
    Ok(())
}
