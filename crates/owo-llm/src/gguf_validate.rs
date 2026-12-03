//! Safe-Rust GGUF binary pre-validator defending against malformed headers, integer overflows
//! (`CVE-2026-27940`, `CVE-2026-33298`), OOM bombs, Python pickle RCE formats, symlink escapes,
//! and unpinned model artifacts.
//!
//! Always compiled and unit-tested regardless of Cargo features.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use owo_core::{ensure_private_dir, validate_safe_subpath};
use sha2::{Digest, Sha256};

use crate::error::{LlmError, LlmResult};

/// Little-endian `GGUF` file magic (`b"GGUF"` = `0x46554747`).
pub const GGUF_MAGIC: u32 = 0x4655_4747;
/// Minimum supported GGUF format version (`2`).
pub const GGUF_MIN_VERSION: u32 = 2;
/// Maximum supported GGUF format version (`3`).
pub const GGUF_MAX_VERSION: u32 = 3;
/// Default GGUF tensor data alignment (`32` bytes).
pub const DEFAULT_GGUF_ALIGNMENT: u64 = 32;
/// Maximum permitted GGUF alignment (`16 MiB`).
pub const MAX_GGUF_ALIGNMENT: u64 = 16 * 1024 * 1024;
/// Default maximum tensor count admitted in a GGUF header (`16,384`).
pub const DEFAULT_MAX_TENSOR_COUNT: u64 = 16_384;
/// Default maximum metadata key-value pairs admitted in a GGUF header (`16,384`).
pub const DEFAULT_MAX_METADATA_KV_COUNT: u64 = 16_384;
/// Default maximum byte length of any single GGUF string (`1 MiB`).
pub const DEFAULT_MAX_STRING_BYTES: u64 = 1024 * 1024;
/// Default maximum element count of any single GGUF metadata array (`1,048,576`, safely above
/// Qwen3's 152K vocabulary while blocking OOM bombs).
pub const DEFAULT_MAX_ARRAY_LEN: u64 = 1_048_576;
/// Default maximum total GGUF header + metadata + tensor-info byte span (`64 MiB`).
pub const DEFAULT_MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Default maximum tensor rank (`4` dimensions per GGML).
pub const DEFAULT_MAX_TENSOR_DIMS: u32 = 4;
/// Default maximum nested GGUF array depth (`4`).
pub const DEFAULT_MAX_NESTING_DEPTH: usize = 4;
/// Hard-banned Python pickle file extensions (arbitrary code execution on load).
pub const BANNED_PICKLE_EXTENSIONS: &[&str] = &["pt", "pth", "bin", "ckpt"];
/// Stack buffer size for bounded streaming reads and SHA-256 hashing (`64 KiB`).
const STREAM_BUF_BYTES: usize = 64 * 1024;
/// Expected character length of a lowercase hex-encoded SHA-256 digest.
const SHA256_HEX_LEN: usize = 64;

/// Configurable upper bounds enforced during safe-Rust GGUF header validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufLimits {
    /// Maximum allowed tensor count.
    pub max_tensor_count: u64,
    /// Maximum allowed metadata KV entry count.
    pub max_metadata_kv_count: u64,
    /// Maximum allowed byte length per string.
    pub max_string_bytes: u64,
    /// Maximum allowed element count per metadata array.
    pub max_array_len: u64,
    /// Maximum allowed combined header + metadata + tensor-table bytes.
    pub max_header_bytes: u64,
    /// Maximum allowed tensor dimensionality.
    pub max_tensor_dims: u32,
    /// Maximum allowed nested metadata array depth.
    pub max_nesting_depth: usize,
}

impl Default for GgufLimits {
    fn default() -> Self {
        Self {
            max_tensor_count: DEFAULT_MAX_TENSOR_COUNT,
            max_metadata_kv_count: DEFAULT_MAX_METADATA_KV_COUNT,
            max_string_bytes: DEFAULT_MAX_STRING_BYTES,
            max_array_len: DEFAULT_MAX_ARRAY_LEN,
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_tensor_dims: DEFAULT_MAX_TENSOR_DIMS,
            max_nesting_depth: DEFAULT_MAX_NESTING_DEPTH,
        }
    }
}

/// Cryptographic pin from the OwO Speak model manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelManifestPin {
    /// Exact expected artifact length in bytes.
    pub expected_bytes: u64,
    /// Expected lowercase 64-character hex SHA-256 digest.
    pub expected_sha256_hex: String,
}

impl ModelManifestPin {
    /// Validates pin syntax before inspecting untrusted files (`PROG-075`).
    pub fn validate(&self) -> LlmResult<()> {
        if self.expected_sha256_hex.len() != SHA256_HEX_LEN
            || !self
                .expected_sha256_hex
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(LlmError::InvalidConfig {
                field: "expected_sha256_hex",
                reason: "must be 64 lowercase hexadecimal characters".to_owned(),
            });
        }
        Ok(())
    }
}

/// Verified metadata extracted from a GGUF artifact that passed all security checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedGguf {
    /// Canonical path verified inside the owned `0700` model root (empty for in-memory checks).
    pub canonical_path: PathBuf,
    /// Validated GGUF version (`2` or `3`).
    pub version: u32,
    /// Validated tensor count.
    pub tensor_count: u64,
    /// Validated metadata KV count.
    pub metadata_kv_count: u64,
    /// Validated tensor data alignment in bytes.
    pub alignment: u64,
    /// Byte offset where tensor data begins.
    pub data_offset: u64,
    /// Verified file byte length.
    pub file_len: u64,
    /// Computed SHA-256 hex digest when verified against a [`ModelManifestPin`].
    pub sha256_hex: Option<String>,
}

/// Rejects any path carrying a banned Python pickle extension (`.pt`, `.pth`, `.bin`, `.ckpt`).
pub fn reject_pickle_extension(path: &Path) -> LlmResult<()> {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if BANNED_PICKLE_EXTENSIONS.contains(&lower.as_str()) {
            return Err(LlmError::PickleFormatBanned {
                path: path.to_path_buf(),
                extension: lower,
            });
        }
    }
    Ok(())
}

/// Validates a GGUF byte slice in memory against structural, checked-arithmetic, and tensor-span
/// security bounds. Never evaluates `tokenizer.chat_template` Jinja metadata.
pub fn validate_gguf_bytes(bytes: &[u8], limits: &GgufLimits) -> LlmResult<ValidatedGguf> {
    let mut cursor = Cursor::new(bytes);
    validate_gguf_reader(&mut cursor, bytes.len() as u64, limits, PathBuf::new())
}

/// Validates a GGUF file on disk inside an owned `0700` `model_root` directory before handing
/// its canonical path to any native C++ or Metal loader.
pub fn validate_gguf_file(
    model_root: &Path,
    relative_path: &Path,
    limits: &GgufLimits,
    pin: Option<&ModelManifestPin>,
) -> LlmResult<ValidatedGguf> {
    reject_pickle_extension(relative_path)?;
    if let Some(manifest_pin) = pin {
        manifest_pin.validate()?;
    }

    let canonical_root = ensure_private_dir(model_root)?;
    let safe_path = validate_safe_subpath(&canonical_root, relative_path)?;
    reject_pickle_extension(&safe_path)?;

    // Open with `O_NOFOLLOW` so a concurrent symlink swap cannot escape `model_root`.
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&safe_path)
        .map_err(|source| LlmError::Io {
            context: "open GGUF artifact with O_NOFOLLOW",
            source,
        })?;

    let metadata = file.metadata().map_err(|source| LlmError::Io {
        context: "stat opened GGUF artifact",
        source,
    })?;
    if !metadata.is_file() {
        return Err(LlmError::Core(owo_core::OwoError::UnsafePath {
            reason: "model artifact must be a regular file".to_owned(),
        }));
    }

    let file_len = metadata.len();
    if let Some(manifest_pin) = pin
        && file_len != manifest_pin.expected_bytes
    {
        return Err(LlmError::ModelSizeMismatch {
            expected: manifest_pin.expected_bytes,
            actual: file_len,
        });
    }

    let canonical_path = std::fs::canonicalize(&safe_path).map_err(|source| LlmError::Io {
        context: "canonicalize validated GGUF path",
        source,
    })?;
    if !canonical_path.starts_with(&canonical_root) {
        return Err(LlmError::Core(owo_core::OwoError::PathEscapesRoot {
            path: canonical_path,
            root: canonical_root,
        }));
    }

    let mut validated = {
        let mut reader = BufReader::new(&mut file);
        validate_gguf_reader(&mut reader, file_len, limits, canonical_path)?
    };

    if let Some(manifest_pin) = pin {
        file.seek(SeekFrom::Start(0))
            .map_err(|source| LlmError::Io {
                context: "rewind GGUF artifact for SHA-256 verification",
                source,
            })?;
        let actual_hex = compute_file_sha256(&mut file)?;
        if !constant_time_eq(
            actual_hex.as_bytes(),
            manifest_pin.expected_sha256_hex.as_bytes(),
        ) {
            return Err(LlmError::ModelSha256Mismatch {
                expected: manifest_pin.expected_sha256_hex.clone(),
                actual: actual_hex,
            });
        }
        validated.sha256_hex = Some(actual_hex);
    }

    Ok(validated)
}

fn compute_file_sha256(file: &mut File) -> LlmResult<String> {
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; STREAM_BUF_BYTES];
    loop {
        let read_n = file.read(&mut buf).map_err(|source| LlmError::Io {
            context: "stream GGUF bytes for SHA-256",
            source,
        })?;
        if read_n == 0 {
            break;
        }
        hasher.update(&buf[..read_n]);
    }
    let digest = hasher.finalize();
    Ok(encode_hex_lower(&digest))
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0F)] as char);
    }
    out
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

struct BoundedReader<'a, R: Read> {
    inner: &'a mut R,
    bytes_read: u64,
    file_len: u64,
    max_header_bytes: u64,
}

impl<'a, R: Read> BoundedReader<'a, R> {
    fn new(inner: &'a mut R, file_len: u64, max_header_bytes: u64) -> Self {
        Self {
            inner,
            bytes_read: 0,
            file_len,
            max_header_bytes,
        }
    }

    fn verify_can_read(&self, count: u64, context: &'static str) -> LlmResult<u64> {
        let next = self
            .bytes_read
            .checked_add(count)
            .ok_or(LlmError::ArithmeticOverflow {
                context: "GGUF header byte counter",
            })?;
        if next > self.max_header_bytes {
            return Err(LlmError::GgufLimitExceeded {
                field: "header_bytes",
                actual: next,
                max: self.max_header_bytes,
            });
        }
        if next > self.file_len {
            return Err(LlmError::GgufUnexpectedEof { context });
        }
        Ok(next)
    }

    fn read_exact_bytes(&mut self, dst: &mut [u8], context: &'static str) -> LlmResult<()> {
        let next = self.verify_can_read(dst.len() as u64, context)?;
        self.inner.read_exact(dst).map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                LlmError::GgufUnexpectedEof { context }
            } else {
                LlmError::Io {
                    context,
                    source: err,
                }
            }
        })?;
        self.bytes_read = next;
        Ok(())
    }

    fn read_u32(&mut self, context: &'static str) -> LlmResult<u32> {
        let mut buf = [0_u8; 4];
        self.read_exact_bytes(&mut buf, context)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64(&mut self, context: &'static str) -> LlmResult<u64> {
        let mut buf = [0_u8; 8];
        self.read_exact_bytes(&mut buf, context)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn skip_exact(&mut self, mut remaining: u64, context: &'static str) -> LlmResult<()> {
        let _ = self.verify_can_read(remaining, context)?;
        let mut scratch = [0_u8; 4096];
        while remaining > 0 {
            let chunk = usize::try_from(remaining.min(scratch.len() as u64)).unwrap_or(4096);
            self.read_exact_bytes(&mut scratch[..chunk], context)?;
            remaining -= chunk as u64;
        }
        Ok(())
    }

    fn read_string(&mut self, max_len: u64, context: &'static str) -> LlmResult<String> {
        let len = self.read_u64(context)?;
        if len > max_len {
            return Err(LlmError::GgufLimitExceeded {
                field: "string_len",
                actual: len,
                max: max_len,
            });
        }
        // Validate against both `max_header_bytes` and `file_len` BEFORE allocating `raw`
        // so a tiny malformed file cannot trigger a 1 MiB heap allocation.
        let _ = self.verify_can_read(len, context)?;
        let len_usize = usize::try_from(len).map_err(|_| LlmError::ArithmeticOverflow {
            context: "GGUF string length conversion",
        })?;
        let mut raw = vec![0_u8; len_usize];
        self.read_exact_bytes(&mut raw, context)?;
        String::from_utf8(raw).map_err(|_| LlmError::GgufInvalidUtf8 { context })
    }

    fn skip_string(&mut self, max_len: u64, context: &'static str) -> LlmResult<()> {
        let len = self.read_u64(context)?;
        if len > max_len {
            return Err(LlmError::GgufLimitExceeded {
                field: "string_len",
                actual: len,
                max: max_len,
            });
        }
        self.skip_exact(len, context)
    }
}

struct TensorSpan {
    name: String,
    offset: u64,
    byte_len: u64,
}

fn validate_gguf_reader<R: Read>(
    reader: &mut R,
    file_len: u64,
    limits: &GgufLimits,
    canonical_path: PathBuf,
) -> LlmResult<ValidatedGguf> {
    let mut r = BoundedReader::new(reader, file_len, limits.max_header_bytes);

    let magic = r.read_u32("magic")?;
    if magic != GGUF_MAGIC {
        return Err(LlmError::InvalidGgufMagic { found: magic });
    }

    let version = r.read_u32("version")?;
    if !(GGUF_MIN_VERSION..=GGUF_MAX_VERSION).contains(&version) {
        return Err(LlmError::UnsupportedGgufVersion { found: version });
    }

    let tensor_count = r.read_u64("tensor_count")?;
    if tensor_count > limits.max_tensor_count {
        return Err(LlmError::GgufLimitExceeded {
            field: "tensor_count",
            actual: tensor_count,
            max: limits.max_tensor_count,
        });
    }

    let metadata_kv_count = r.read_u64("metadata_kv_count")?;
    if metadata_kv_count > limits.max_metadata_kv_count {
        return Err(LlmError::GgufLimitExceeded {
            field: "metadata_kv_count",
            actual: metadata_kv_count,
            max: limits.max_metadata_kv_count,
        });
    }

    let mut alignment = DEFAULT_GGUF_ALIGNMENT;
    for _ in 0..metadata_kv_count {
        let key = r.read_string(limits.max_string_bytes, "metadata key")?;
        let value_type = r.read_u32("metadata value type")?;

        // Extract `general.alignment` safely; ignore `tokenizer.chat_template` without evaluating.
        if key == "general.alignment" {
            let parsed_align = read_alignment_value(&mut r, value_type)?;
            if parsed_align == 0
                || !parsed_align.is_power_of_two()
                || parsed_align > MAX_GGUF_ALIGNMENT
            {
                return Err(LlmError::InvalidGgufAlignment {
                    alignment: parsed_align,
                });
            }
            alignment = parsed_align;
        } else {
            skip_metadata_value(&mut r, value_type, limits, 0)?;
        }
    }

    let tensor_cap = usize::try_from(tensor_count).map_err(|_| LlmError::ArithmeticOverflow {
        context: "GGUF tensor table capacity",
    })?;
    let mut tensors = Vec::with_capacity(tensor_cap.min(1024));

    for tensor_idx in 0..tensor_count {
        let name = r.read_string(limits.max_string_bytes, "tensor name")?;
        let n_dims = r.read_u32("tensor n_dims")?;
        if n_dims > limits.max_tensor_dims {
            return Err(LlmError::GgufLimitExceeded {
                field: "tensor_n_dims",
                actual: u64::from(n_dims),
                max: u64::from(limits.max_tensor_dims),
            });
        }

        let mut total_elements: u64 = 1;
        for _ in 0..n_dims {
            let dim = r.read_u64("tensor dimension")?;
            total_elements =
                total_elements
                    .checked_mul(dim)
                    .ok_or(LlmError::ArithmeticOverflow {
                        context: "GGUF tensor element count",
                    })?;
        }

        let raw_ggml_type = r.read_u32("tensor ggml_type")?;
        let (block_size, type_size) =
            ggml_type_layout(raw_ggml_type).ok_or(LlmError::InvalidGgufTensorType {
                tensor_index: tensor_idx,
                raw_type: raw_ggml_type,
            })?;
        let byte_len = compute_tensor_byte_len(total_elements, block_size, type_size)?;
        let offset = r.read_u64("tensor data offset")?;

        tensors.push(TensorSpan {
            name,
            offset,
            byte_len,
        });
    }

    let data_offset = align_up_checked(r.bytes_read, alignment)?;
    if data_offset > file_len {
        return Err(LlmError::GgufUnexpectedEof {
            context: "aligned tensor data section",
        });
    }

    for tensor in &tensors {
        let tensor_start =
            data_offset
                .checked_add(tensor.offset)
                .ok_or(LlmError::ArithmeticOverflow {
                    context: "GGUF tensor start offset",
                })?;
        let tensor_end =
            tensor_start
                .checked_add(tensor.byte_len)
                .ok_or(LlmError::ArithmeticOverflow {
                    context: "GGUF tensor end offset",
                })?;
        if tensor_end > file_len {
            return Err(LlmError::GgufTensorOutOfBounds {
                tensor_name: tensor.name.clone(),
                end_offset: tensor_end,
                file_len,
            });
        }
    }

    Ok(ValidatedGguf {
        canonical_path,
        version,
        tensor_count,
        metadata_kv_count,
        alignment,
        data_offset,
        file_len,
        sha256_hex: None,
    })
}

fn read_alignment_value<R: Read>(r: &mut BoundedReader<'_, R>, value_type: u32) -> LlmResult<u64> {
    match value_type {
        4 => Ok(u64::from(r.read_u32("general.alignment u32")?)),
        10 => r.read_u64("general.alignment u64"),
        _ => Err(LlmError::InvalidGgufMetadataType {
            raw_type: value_type,
        }),
    }
}

fn skip_metadata_value<R: Read>(
    r: &mut BoundedReader<'_, R>,
    value_type: u32,
    limits: &GgufLimits,
    depth: usize,
) -> LlmResult<()> {
    match value_type {
        // UINT8, INT8, BOOL
        0 | 1 | 7 => r.skip_exact(1, "metadata scalar 1B"),
        // UINT16, INT16
        2 | 3 => r.skip_exact(2, "metadata scalar 2B"),
        // UINT32, INT32, FLOAT32
        4..=6 => r.skip_exact(4, "metadata scalar 4B"),
        // UINT64, INT64, FLOAT64
        10..=12 => r.skip_exact(8, "metadata scalar 8B"),
        // STRING
        8 => r.skip_string(limits.max_string_bytes, "metadata string"),
        // ARRAY
        9 => {
            if depth >= limits.max_nesting_depth {
                return Err(LlmError::GgufLimitExceeded {
                    field: "array_nesting_depth",
                    actual: (depth + 1) as u64,
                    max: limits.max_nesting_depth as u64,
                });
            }
            let elem_type = r.read_u32("metadata array elem_type")?;
            let count = r.read_u64("metadata array len")?;
            if count > limits.max_array_len {
                return Err(LlmError::GgufLimitExceeded {
                    field: "array_len",
                    actual: count,
                    max: limits.max_array_len,
                });
            }
            if let Some(elem_width) = fixed_scalar_width(elem_type) {
                let total_bytes =
                    count
                        .checked_mul(elem_width)
                        .ok_or(LlmError::ArithmeticOverflow {
                            context: "GGUF scalar array byte size",
                        })?;
                r.skip_exact(total_bytes, "metadata scalar array")
            } else {
                for _ in 0..count {
                    skip_metadata_value(r, elem_type, limits, depth + 1)?;
                }
                Ok(())
            }
        }
        other => Err(LlmError::InvalidGgufMetadataType { raw_type: other }),
    }
}

fn fixed_scalar_width(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Official GGML tensor quantization layout `(block_size_elements, block_size_bytes)`.
fn ggml_type_layout(raw_type: u32) -> Option<(u64, u64)> {
    match raw_type {
        0 => Some((1, 4)),      // F32
        1 => Some((1, 2)),      // F16
        2 => Some((32, 18)),    // Q4_0
        3 => Some((32, 20)),    // Q4_1
        6 => Some((32, 22)),    // Q5_0
        7 => Some((32, 24)),    // Q5_1
        8 => Some((32, 34)),    // Q8_0
        9 => Some((32, 36)),    // Q8_1
        10 => Some((256, 84)),  // Q2_K
        11 => Some((256, 110)), // Q3_K
        12 => Some((256, 144)), // Q4_K
        13 => Some((256, 176)), // Q5_K
        14 => Some((256, 210)), // Q6_K
        15 => Some((256, 292)), // Q8_K
        16 => Some((256, 66)),  // IQ2_XXS
        17 => Some((256, 74)),  // IQ2_XS
        18 => Some((256, 98)),  // IQ3_XXS
        19 => Some((256, 50)),  // IQ1_S
        20 => Some((32, 18)),   // IQ4_NL
        21 => Some((256, 110)), // IQ3_S
        22 => Some((256, 82)),  // IQ2_S
        23 => Some((256, 136)), // IQ4_XS
        24 => Some((1, 1)),     // I8
        25 => Some((1, 2)),     // I16
        26 => Some((1, 4)),     // I32
        27 => Some((1, 8)),     // I64
        28 => Some((1, 8)),     // F64
        29 => Some((256, 56)),  // IQ1_M
        30 => Some((1, 2)),     // BF16
        34 => Some((256, 54)),  // TQ1_0
        35 => Some((256, 66)),  // TQ2_0
        39 => Some((32, 17)),   // MXFP4
        _ => None,
    }
}

fn compute_tensor_byte_len(total_elements: u64, block_size: u64, type_size: u64) -> LlmResult<u64> {
    let padded =
        total_elements
            .checked_add(block_size - 1)
            .ok_or(LlmError::ArithmeticOverflow {
                context: "GGUF tensor block rounding",
            })?;
    let blocks = padded / block_size;
    blocks
        .checked_mul(type_size)
        .ok_or(LlmError::ArithmeticOverflow {
            context: "GGUF tensor byte length",
        })
}

fn align_up_checked(offset: u64, alignment: u64) -> LlmResult<u64> {
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or(LlmError::ArithmeticOverflow {
                context: "GGUF data_offset alignment",
            })
    }
}
