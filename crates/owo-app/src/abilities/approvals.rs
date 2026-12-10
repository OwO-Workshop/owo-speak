use super::*;

/// Returns `true` when `value` (or any nested string value or object key) matches a `RULE-036`
/// secret pattern (`LeakKind::PrivateKey` or `LeakKind::SecretToken`).
///
/// `LeakKind::HighEntropySecret` is intentionally excluded here because `dict_learn::looks_like_secret`
/// classifies pure numeric strings like semantic versions (`"0.3.2"`) as high-entropy.
/// Skips the `"approval_token"` object key's value when it is a validated `apr_<hex>` token.
#[must_use]
pub fn value_has_secret(value: &Value) -> bool {
    match value {
        Value::String(s) => string_has_secret(s),
        Value::Array(items) => items.iter().any(value_has_secret),
        Value::Object(map) => map_has_secret(map),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// Returns `true` when any key or value in `map` matches a `RULE-036` secret pattern.
#[must_use]
pub fn map_has_secret(map: &Map<String, Value>) -> bool {
    map.iter().any(|(k, v)| {
        if string_has_secret(k) {
            return true;
        }
        if k == "approval_token" && v.as_str().is_some_and(is_valid_approval_id) {
            return false;
        }
        value_has_secret(v)
    })
}

pub(super) fn string_has_secret(text: &str) -> bool {
    scan_adr0002_leaks(text)
        .iter()
        .any(|kind| matches!(kind, LeakKind::PrivateKey | LeakKind::SecretToken))
}

/// Produces a deterministic sorted-key canonical JSON representation hashed with SHA-256
/// (lowercase 64-character hex), stripping any top-level `"approval_token"` key so MCP and
/// `command.invoke` callers produce identical argument digests.
#[must_use]
pub fn canonical_arguments_sha256_hex(arguments: &Map<String, Value>) -> String {
    let mut filtered = Map::with_capacity(arguments.len());
    for (k, v) in arguments {
        if k != "approval_token" {
            filtered.insert(k.clone(), v.clone());
        }
    }
    let canonical = canonicalize_json(&Value::Object(filtered));
    let encoded = serde_json::to_vec(&canonical).unwrap_or_default();
    let digest = Sha256::digest(&encoded);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push(HEX[(byte >> 4) as usize] as char);
        hex.push(HEX[(byte & 0x0f) as usize] as char);
    }
    hex
}

pub(super) fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = Map::with_capacity(map.len());
            for k in keys {
                if let Some(v) = map.get(k) {
                    out.insert(k.clone(), canonicalize_json(v));
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// On-disk Pillar 5 single-use approval record stored at
/// `~/Library/Application Support/owo/approvals/apr_<hex>.json` (`0600`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskApprovalToken {
    /// Single-use approval token identifier (`apr_<16..64 lowercase hex>`).
    pub id: String,
    /// Bound command name (`speak.<action>` or `owo_speak_<action>`).
    pub command: String,
    /// Lowercase 64-char SHA-256 hex digest of canonical sorted-key arguments (excluding `approval_token`).
    pub args_hash: String,
    /// Lifecycle status (`"pending"`, `"approved"`, `"consumed"`, `"denied"`, `"expired"`).
    pub status: String,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_secs: u64,
    /// Expiration timestamp (Unix seconds).
    pub expires_at_unix_secs: u64,
    /// Consumption timestamp (Unix seconds) once consumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consumed_at_unix_secs: Option<u64>,
}

/// Returns the default standalone Pillar 5 approvals directory
/// (`~/Library/Application Support/owo/approvals`).
#[must_use]
pub fn default_approvals_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("owo")
            .join("approvals")
    })
}

/// Atomically writes a `0600` [`DiskApprovalToken`] record inside a `0700` `approvals_dir`.
///
/// Fails closed if `record.id` is not a valid `apr_<16..64 hex>` identifier or on I/O errors.
pub fn write_disk_approval_token(
    approvals_dir: &Path,
    record: &DiskApprovalToken,
) -> AppResult<PathBuf> {
    if !is_valid_approval_id(&record.id) {
        return Err(AppError::Config {
            context: "approval_token",
            message: format!("invalid approval_token id `{}`", record.id),
        });
    }
    let dir = ensure_private_dir(approvals_dir)?;
    let bytes = serde_json::to_vec_pretty(record).map_err(|err| AppError::Config {
        context: "serialize DiskApprovalToken",
        message: err.to_string(),
    })?;
    let filename = format!("{}.json", record.id);
    let written = atomic_write_private(&dir, Path::new(&filename), &bytes)?;
    Ok(written)
}

pub(super) struct ApprovalDirLock {
    pub(super) file: File,
}

impl ApprovalDirLock {
    pub(super) fn acquire(approvals_dir: &Path) -> Result<Self, ErrorObject> {
        let lock_path = approvals_dir.join(".approvals.lock");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&lock_path)
            .map_err(|_| {
                ErrorObject::new(
                    ErrorCode::Unauthorized,
                    "Failed to open approvals lock file.",
                )
            })?;
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the lifetime of `file`,
        // and `LOCK_EX` is a valid `flock(2)` operation flag.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(ErrorObject::new(
                ErrorCode::InternalError,
                "Failed to acquire exclusive approvals lock.",
            ));
        }
        Ok(Self { file })
    }
}

impl Drop for ApprovalDirLock {
    fn drop(&mut self) {
        // SAFETY: `self.file.as_raw_fd()` is open until `self.file` drops immediately after this.
        let _ = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
    }
}

/// Verifies and atomically consumes a single-use Pillar 5 on-disk approval token
/// (`<approvals_dir>/<token>.json`) bound to `(command, sha256(canonical_arguments))` with TTL check.
///
/// Holds an exclusive `flock` on `<approvals_dir>/.approvals.lock` and opens the token with
/// `O_NOFOLLOW` + `fstat` so concurrent processes cannot replay a single-use token or exploit
/// symlink TOCTOU races.
pub fn verify_and_consume_disk_approval(
    approvals_dir: &Path,
    token: &str,
    command: &str,
    arguments: &Map<String, Value>,
    now_unix_secs: u64,
) -> Result<(), ErrorObject> {
    if !is_valid_approval_id(token) {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Malformed approval_token (expected apr_<16..64 lowercase hex>).",
        ));
    }

    let dir_meta = fs::symlink_metadata(approvals_dir).map_err(|_| {
        ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approvals directory not available for standalone token verification.",
        )
    })?;
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approvals directory must be a non-symlink directory.",
        ));
    }
    if (dir_meta.mode() & 0o077) != 0 {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approvals directory has insecure permissions (expected 0700).",
        ));
    }

    let _lock = ApprovalDirLock::acquire(approvals_dir)?;

    let filename = format!("{token}.json");
    let token_path = approvals_dir.join(&filename);
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&token_path)
        .map_err(|_| {
            ErrorObject::new(
                ErrorCode::Unauthorized,
                "Unknown, symlinked, or unreadable approval_token.",
            )
        })?;
    let file_meta = file.metadata().map_err(|_| {
        ErrorObject::new(
            ErrorCode::Unauthorized,
            "Failed to inspect approval token file metadata.",
        )
    })?;
    if !file_meta.is_file() {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token file must be a regular file.",
        ));
    }
    if (file_meta.mode() & 0o077) != 0 {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token file has insecure permissions (expected 0600).",
        ));
    }
    if file_meta.len() > MAX_APPROVAL_FILE_BYTES as u64 {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token file exceeds size bound.",
        ));
    }

    let mut raw = Vec::new();
    file.by_ref()
        .take((MAX_APPROVAL_FILE_BYTES as u64).saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|_| {
            ErrorObject::new(
                ErrorCode::Unauthorized,
                "Failed to read approval token file.",
            )
        })?;
    if raw.len() > MAX_APPROVAL_FILE_BYTES {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token file exceeds size bound.",
        ));
    }

    let mut record: DiskApprovalToken = serde_json::from_slice(&raw).map_err(|_| {
        ErrorObject::new(
            ErrorCode::Unauthorized,
            "Malformed approval token JSON record.",
        )
    })?;

    if !ct_eq_bytes(record.id.as_bytes(), token.as_bytes()) {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token id mismatch.",
        ));
    }
    if record.status != "approved" {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token is not approved or has already been consumed.",
        ));
    }
    if record.expires_at_unix_secs <= now_unix_secs {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token has expired.",
        ));
    }

    let expected_cmd = canonical_command_name(command);
    let record_cmd = canonical_command_name(&record.command);
    if expected_cmd.is_none() || expected_cmd != record_cmd {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token command binding mismatch.",
        ));
    }

    let expected_hash = canonical_arguments_sha256_hex(arguments);
    if !ct_eq_bytes(record.args_hash.as_bytes(), expected_hash.as_bytes()) {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token arguments hash binding mismatch.",
        ));
    }

    // Consume single-use token atomically on disk BEFORE returning success.
    record.status = "consumed".to_owned();
    record.consumed_at_unix_secs = Some(now_unix_secs);
    let consumed_bytes = serde_json::to_vec_pretty(&record).map_err(|_| {
        ErrorObject::new(
            ErrorCode::InternalError,
            "Failed to serialize consumed approval token.",
        )
    })?;
    atomic_write_private(approvals_dir, Path::new(&filename), &consumed_bytes).map_err(|_| {
        ErrorObject::new(
            ErrorCode::InternalError,
            "Failed to atomically consume approval token on disk.",
        )
    })?;

    Ok(())
}
