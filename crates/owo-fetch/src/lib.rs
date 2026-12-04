//! Isolated, ephemeral, zero-TCC model fetcher and SHA-256 verifier for OwO Speak.
//!
//! `owo-fetch` is the **sole** crate in OwO Speak permitted to perform outbound TLS 1.3 HTTPS
//! downloads (`rustls` + `ureq`). All core runtime crates remain provably zero-network via
//! root `deny.toml`.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Ephemeral CLI argument parsing and command execution.
pub mod cli;
/// Typed domain errors for `owo-fetch`.
pub mod error;
/// Streaming SHA-256 verification, RAII `.part` staging, safe archive extraction, import, and verify.
pub mod fs_ops;
/// Declarative embedded `models.toml` manifest schema and validation.
pub mod manifest;
/// ANE-sandbox-compatible (`com.apple.aned.read-only`) destination resolution and permission checks.
pub mod paths;
/// Pure security policy primitives (pickle ban, HTTPS host allowlist, archive path validation).
pub mod policy;
/// Narrow `ByteStreamSource` seam and strict TLS 1.3-only `rustls` HTTPS transport.
pub mod transport;

pub use cli::{Command, execute_command, parse_args};
pub use error::{FetchError, FetchResult};
pub use fs_ops::{
    InstallReport, ModelVerifyStatus, VerifiedModelEntry, VerifyReport, download_model,
    extract_verified_archive, hash_directory_tree, import_local_model, sha256_hex,
    verify_models_dir,
};
pub use manifest::{ModelEntry, ModelFormat, ModelManifest, ModelRole};
pub use paths::{
    DestinationSource, PathEnv, ResolvedDestination, check_ane_sandbox_compatibility,
    prepare_destination_dir, resolve_destination, validate_existing_models_dir,
};
pub use transport::{ByteStreamSource, RustlsTls13Transport, StreamResponse};
