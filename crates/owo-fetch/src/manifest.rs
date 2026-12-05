//! Declarative pinned model manifest (`models.toml`) parser and validator.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{FetchError, FetchResult};
use crate::policy;

/// Embedded pinned model manifest shipped inside the `owo-fetch` binary.
pub const EMBEDDED_MANIFEST_TOML: &str = include_str!("../models.toml");

/// Supported schema version for `models.toml`.
pub const SUPPORTED_MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Functional role of a model in the OwO Speak pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelRole {
    /// Automatic speech recognition model (Parakeet TDT on ANE).
    Asr,
    /// Post-ASR transcript cleanup micro-LLM (Qwen3).
    Cleanup,
    /// On-demand Meeting Mode speaker diarization model.
    Diarizer,
}

impl fmt::Display for ModelRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Asr => f.write_str("asr"),
            Self::Cleanup => f.write_str("cleanup"),
            Self::Diarizer => f.write_str("diarizer"),
        }
    }
}

/// On-disk weight artifact format permitted by OwO Speak (pickle formats are never representable).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    /// Precompiled Apple CoreML `.mlmodelc` directory bundle (distributed as `.tar.gz`/`.tar`).
    Mlmodelc,
    /// Multi-file MLX weight bundle directory (`config.json` + `model.safetensors` + `tokenizer.json`,
    /// distributed as `.tar.gz`/`.tar`).
    MlxBundle,
    /// Hugging Face / MLX safe tensor archive (`.safetensors`).
    Safetensors,
    /// Quantized llama.cpp / Metal GGUF weights (`.gguf`).
    Gguf,
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mlmodelc => f.write_str("mlmodelc"),
            Self::MlxBundle => f.write_str("mlx_bundle"),
            Self::Safetensors => f.write_str("safetensors"),
            Self::Gguf => f.write_str("gguf"),
        }
    }
}

/// Single declarative pinned model entry in `models.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    /// Canonical stable model identifier (e.g. `qwen3-0.6b`).
    pub id: String,
    /// Human-readable display title.
    pub display_name: String,
    /// Pipeline role (`asr`, `cleanup`, `diarizer`).
    pub role: ModelRole,
    /// Safe weight container format (`mlmodelc`, `mlx_bundle`, `safetensors`, `gguf`).
    pub format: ModelFormat,
    /// Pinned HTTPS URL on an allowlisted host.
    pub url: String,
    /// Exact pinned byte size of the downloadable artifact.
    pub byte_size: u64,
    /// Exact pinned lowercase 64-hex SHA-256 digest of the downloadable artifact.
    pub sha256: String,
    /// Optional exact total byte size of extracted regular files for `.mlmodelc` directory bundles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extracted_byte_size: Option<u64>,
    /// Optional deterministic tree SHA-256 of extracted `.mlmodelc` directory bundles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extracted_sha256: Option<String>,
    /// OSI-permissive or CC-BY-4.0 SPDX license identifier.
    pub license_spdx: String,
    /// HTTPS link to the upstream license text.
    pub license_url: String,
    /// Required human-readable attribution notice.
    pub attribution: String,
    /// Whether the model is optional (absent optional models do not fail `--verify`).
    ///
    /// Exactly the models in `owo_core::ModelSelection::default()` are required, so `--verify`
    /// passes on a machine holding only the defaults; a test pins the two sets together.
    pub optional: bool,
}

impl ModelEntry {
    /// Returns the canonical filename or bundle directory name inside `<dest>`.
    pub fn installed_name(&self) -> String {
        match self.format {
            ModelFormat::Mlmodelc => format!("{}.mlmodelc", self.id),
            ModelFormat::MlxBundle => self.id.clone(),
            ModelFormat::Safetensors => format!("{}.safetensors", self.id),
            ModelFormat::Gguf => format!("{}.gguf", self.id),
        }
    }

    /// Returns `true` when the downloadable payload is a `.tar.gz` or `.tar` archive bundle.
    pub fn is_archive_download(&self) -> bool {
        matches!(self.format, ModelFormat::Mlmodelc | ModelFormat::MlxBundle)
    }

    /// Returns the expected `(byte_size, sha256)` for the installed on-disk artifact.
    ///
    /// For `.mlmodelc` bundles with pinned extracted tree hashes, returns the extracted pair;
    /// otherwise falls back to the direct artifact `(byte_size, sha256)`.
    pub fn expected_installed_pin(&self) -> (u64, &str) {
        match (self.extracted_byte_size, self.extracted_sha256.as_deref()) {
            (Some(size), Some(digest)) => (size, digest),
            _ => (self.byte_size, self.sha256.as_str()),
        }
    }
}

/// Validated collection of pinned models loaded from `models.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelManifest {
    /// Manifest schema version (must equal [`SUPPORTED_MANIFEST_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Ordered list of pinned model entries.
    pub models: Vec<ModelEntry>,
}

impl ModelManifest {
    /// Loads and validates the embedded `models.toml` shipped with `owo-fetch`.
    pub fn embedded() -> FetchResult<Self> {
        Self::parse_and_validate(EMBEDDED_MANIFEST_TOML)
    }

    /// Parses and validates a `models.toml` document against every schema and security invariant.
    ///
    /// Fails with [`FetchError::ManifestParse`] on malformed TOML or unknown fields, otherwise
    /// with whatever [`Self::validate`] rejects.
    pub fn parse_and_validate(toml_str: &str) -> FetchResult<Self> {
        let manifest: Self = toml::from_str(toml_str).map_err(|err| FetchError::ManifestParse {
            message: err.to_string(),
        })?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Looks up a model entry by its canonical `id`.
    pub fn find(&self, id: &str) -> FetchResult<&ModelEntry> {
        self.models
            .iter()
            .find(|entry| entry.id == id)
            .ok_or_else(|| FetchError::UnknownModelId { id: id.to_owned() })
    }

    /// Validates every invariant on this manifest.
    ///
    /// Fails with [`FetchError::ManifestValidation`] on a wrong `schema_version` or an empty
    /// model list, then on the first entry `validate_entry` rejects.
    pub fn validate(&self) -> FetchResult<()> {
        if self.schema_version != SUPPORTED_MANIFEST_SCHEMA_VERSION {
            return Err(FetchError::ManifestValidation {
                model_id: "<manifest>".to_owned(),
                field: "schema_version",
                reason: format!(
                    "expected schema_version {SUPPORTED_MANIFEST_SCHEMA_VERSION}, got {}",
                    self.schema_version
                ),
            });
        }
        if self.models.is_empty() {
            return Err(FetchError::ManifestValidation {
                model_id: "<manifest>".to_owned(),
                field: "models",
                reason: "manifest must contain at least one model entry".to_owned(),
            });
        }

        let mut seen_ids = BTreeSet::new();
        for entry in &self.models {
            validate_entry(entry, &mut seen_ids)?;
        }
        Ok(())
    }
}

/// Checks one entry's id, pins, URL, license and attribution against the security policy, and
/// records its id in `seen_ids`.
///
/// Fails on the first violation: [`FetchError::ManifestValidation`] names the field, while a
/// download or license URL rejected by [`policy`] returns that check's error (for example
/// [`FetchError::DisallowedUrl`] or [`FetchError::BannedPickleArtifact`]).
fn validate_entry(entry: &ModelEntry, seen_ids: &mut BTreeSet<String>) -> FetchResult<()> {
    if !policy::validate_model_id(&entry.id) {
        return Err(FetchError::ManifestValidation {
            model_id: entry.id.clone(),
            field: "id",
            reason: "id must be 1..=64 ASCII [a-z0-9._-] characters without `..` or leading/trailing `.`"
                .to_owned(),
        });
    }
    if !seen_ids.insert(entry.id.clone()) {
        return Err(FetchError::ManifestValidation {
            model_id: entry.id.clone(),
            field: "id",
            reason: "duplicate model id in manifest".to_owned(),
        });
    }
    if entry.display_name.trim().is_empty() || entry.display_name.chars().any(char::is_control) {
        return Err(FetchError::ManifestValidation {
            model_id: entry.id.clone(),
            field: "display_name",
            reason: "display_name must be non-empty single-line text".to_owned(),
        });
    }

    let validated_url = policy::validate_download_url(&entry.url)?;
    if entry.is_archive_download()
        && !validated_url.path().ends_with(".tar.gz")
        && !validated_url.path().ends_with(".tar")
    {
        return Err(FetchError::ManifestValidation {
            model_id: entry.id.clone(),
            field: "url",
            reason: format!(
                "{} manifest download URL must point to a .tar.gz or .tar bundle",
                entry.format
            ),
        });
    }

    if entry.byte_size == 0 {
        return Err(FetchError::ManifestValidation {
            model_id: entry.id.clone(),
            field: "byte_size",
            reason: "byte_size must be greater than zero".to_owned(),
        });
    }
    if !policy::is_valid_sha256_hex(&entry.sha256) {
        return Err(FetchError::ManifestValidation {
            model_id: entry.id.clone(),
            field: "sha256",
            reason: "sha256 must be exactly 64 lowercase hexadecimal characters".to_owned(),
        });
    }

    match (entry.extracted_byte_size, entry.extracted_sha256.as_deref()) {
        (None, None) => {}
        (Some(size), Some(digest)) => {
            if size == 0 {
                return Err(FetchError::ManifestValidation {
                    model_id: entry.id.clone(),
                    field: "extracted_byte_size",
                    reason: "extracted_byte_size must be greater than zero".to_owned(),
                });
            }
            if !policy::is_valid_sha256_hex(digest) {
                return Err(FetchError::ManifestValidation {
                    model_id: entry.id.clone(),
                    field: "extracted_sha256",
                    reason: "extracted_sha256 must be exactly 64 lowercase hexadecimal characters"
                        .to_owned(),
                });
            }
        }
        _ => {
            return Err(FetchError::ManifestValidation {
                model_id: entry.id.clone(),
                field: "extracted_sha256",
                reason: "extracted_byte_size and extracted_sha256 must either both be set or both omitted"
                    .to_owned(),
            });
        }
    }

    if !policy::is_allowed_license_spdx(&entry.license_spdx) {
        return Err(FetchError::ManifestValidation {
            model_id: entry.id.clone(),
            field: "license_spdx",
            reason: format!(
                "license `{}` is not on the permissive OSI/CC-BY-4.0 allowlist",
                entry.license_spdx
            ),
        });
    }
    policy::validate_license_url(&entry.license_url)?;

    if entry.attribution.trim().is_empty() || entry.attribution.chars().any(char::is_control) {
        return Err(FetchError::ManifestValidation {
            model_id: entry.id.clone(),
            field: "attribution",
            reason: "attribution must be non-empty single-line text".to_owned(),
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_manifest_is_valid_and_contains_the_published_bundles() -> FetchResult<()> {
        let manifest = ModelManifest::embedded()?;
        assert_eq!(manifest.schema_version, 1);
        assert_eq!(manifest.models.len(), 4);

        for id in [
            "parakeet-tdt-0.6b-v2",
            "parakeet-tdt-0.6b-v3",
            "qwen3-0.6b",
            "qwen3-1.7b",
        ] {
            let entry = manifest.find(id)?;
            assert!(!entry.attribution.is_empty());
            assert!(policy::is_allowed_license_spdx(&entry.license_spdx));
        }

        for (id, optional) in [
            ("parakeet-tdt-0.6b-v2", false),
            ("parakeet-tdt-0.6b-v3", true),
        ] {
            let parakeet = manifest.find(id)?;
            assert_eq!(parakeet.format, ModelFormat::Mlmodelc);
            assert_eq!(parakeet.installed_name(), format!("{id}.mlmodelc"));
            assert_eq!(parakeet.license_spdx, "CC-BY-4.0");
            assert_eq!(parakeet.optional, optional);
        }

        let qwen06 = manifest.find("qwen3-0.6b")?;
        assert_eq!(qwen06.format, ModelFormat::MlxBundle);
        assert_eq!(qwen06.installed_name(), "qwen3-0.6b");
        assert!(qwen06.is_archive_download());
        assert!(qwen06.optional);

        let qwen17 = manifest.find("qwen3-1.7b")?;
        assert_eq!(qwen17.format, ModelFormat::MlxBundle);
        assert_eq!(qwen17.installed_name(), "qwen3-1.7b");
        assert!(qwen17.is_archive_download());
        assert!(!qwen17.optional);
        Ok(())
    }

    /// `--verify` must pass on a machine holding exactly the app's default models (#117).
    #[test]
    fn required_models_equal_the_app_default_models() -> FetchResult<()> {
        let manifest = ModelManifest::embedded()?;
        let defaults = owo_core::ModelSelection::default();
        let mut required: Vec<&str> = manifest
            .models
            .iter()
            .filter(|m| !m.optional)
            .map(|m| m.id.as_str())
            .collect();
        required.sort_unstable();
        let mut expected = vec![
            defaults.asr_model_id.as_str(),
            defaults.cleanup_model_id.as_str(),
        ];
        expected.sort_unstable();
        assert_eq!(required, expected);
        Ok(())
    }

    /// Flags obviously hand-typed digests (sequential hex runs or one repeated character).
    /// The real guarantee is that every pin matches the published release asset.
    fn looks_synthetic_sha256(hex: &str) -> bool {
        const RUN: usize = 8;
        let digits: Vec<i16> = hex
            .chars()
            .filter_map(|c| c.to_digit(16))
            .map(|d| d as i16)
            .collect();
        digits.windows(RUN).any(|w| {
            let step = w[1] - w[0];
            (-1..=1).contains(&step) && w.windows(2).all(|p| p[1] - p[0] == step)
        })
    }

    #[test]
    fn embedded_manifest_has_no_synthetic_pins() -> FetchResult<()> {
        const MIB: u64 = 1024 * 1024;
        let manifest = ModelManifest::embedded()?;
        let mut seen = BTreeSet::new();
        for entry in &manifest.models {
            let digests =
                std::iter::once(entry.sha256.as_str()).chain(entry.extracted_sha256.as_deref());
            for digest in digests {
                assert!(
                    !looks_synthetic_sha256(digest),
                    "{}: synthetic-looking sha256 {digest}",
                    entry.id
                );
                assert!(
                    seen.insert(digest.to_owned()),
                    "{}: sha256 {digest} reused",
                    entry.id
                );
            }
            let sizes = std::iter::once(entry.byte_size).chain(entry.extracted_byte_size);
            for size in sizes {
                // Real archives almost never land on a whole MiB; placeholders usually do.
                assert_ne!(
                    size % MIB,
                    0,
                    "{}: byte size {size} is a whole MiB",
                    entry.id
                );
            }
        }
        Ok(())
    }

    #[test]
    fn synthetic_sha256_heuristic_flags_placeholders_only() {
        assert!(looks_synthetic_sha256(
            "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0"
        ));
        assert!(looks_synthetic_sha256(&"a".repeat(64)));
        assert!(!looks_synthetic_sha256(
            "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2"
        ));
    }

    #[test]
    fn manifest_rejects_bad_hash_zero_size_non_osi_license_http_and_pickle() {
        let base = r#"
schema_version = 1

[[models]]
id = "test-model"
display_name = "Test Model"
role = "cleanup"
format = "safetensors"
url = "https://huggingface.co/org/repo/resolve/main/model.safetensors"
byte_size = 1024
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
license_spdx = "Apache-2.0"
license_url = "https://www.apache.org/licenses/LICENSE-2.0"
attribution = "Test Org (Apache-2.0)."
optional = false
"#;
        assert!(ModelManifest::parse_and_validate(base).is_ok());

        let bad_hash = base.replace(
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        );
        assert!(matches!(
            ModelManifest::parse_and_validate(&bad_hash),
            Err(FetchError::ManifestValidation {
                field: "sha256",
                ..
            })
        ));

        let zero_size = base.replace("byte_size = 1024", "byte_size = 0");
        assert!(matches!(
            ModelManifest::parse_and_validate(&zero_size),
            Err(FetchError::ManifestValidation {
                field: "byte_size",
                ..
            })
        ));

        let bad_license = base.replace("Apache-2.0", "Gemma-Terms-of-Use");
        assert!(matches!(
            ModelManifest::parse_and_validate(&bad_license),
            Err(FetchError::ManifestValidation {
                field: "license_spdx",
                ..
            })
        ));

        let plain_http = base.replace("https://huggingface.co", "http://huggingface.co");
        assert!(matches!(
            ModelManifest::parse_and_validate(&plain_http),
            Err(FetchError::DisallowedUrl { .. })
        ));

        let pickle_url = base.replace("model.safetensors", "pytorch_model.bin");
        assert!(matches!(
            ModelManifest::parse_and_validate(&pickle_url),
            Err(FetchError::BannedPickleArtifact { .. })
        ));

        let dup = format!(
            "{base}\n[[models]]\nid = \"test-model\"\ndisplay_name = \"Dup\"\nrole = \"cleanup\"\nformat = \"gguf\"\nurl = \"https://huggingface.co/org/repo/resolve/main/m.gguf\"\nbyte_size = 10\nsha256 = \"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"\nlicense_spdx = \"MIT\"\nlicense_url = \"https://opensource.org/license/mit\"\nattribution = \"Dup\"\noptional = true\n"
        );
        assert!(matches!(
            ModelManifest::parse_and_validate(&dup),
            Err(FetchError::ManifestValidation { field: "id", .. })
        ));
    }

    #[test]
    fn mlx_bundle_format_validates_archive_url_and_directory_name() -> FetchResult<()> {
        let mlx_toml = r#"
schema_version = 1

[[models]]
id = "qwen3-0.6b-mlx"
display_name = "Qwen3 0.6B MLX 4-bit Bundle"
role = "cleanup"
format = "mlx_bundle"
url = "https://github.com/OwO-Workshop/owo-speak/releases/download/models-v0.1.0/qwen3-0.6b-mlx.tar.gz"
byte_size = 367001600
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
extracted_byte_size = 370000000
extracted_sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
license_spdx = "Apache-2.0"
license_url = "https://www.apache.org/licenses/LICENSE-2.0"
attribution = "Qwen3-0.6B by Alibaba Cloud Qwen Team (Apache-2.0)."
optional = true
"#;
        let manifest = ModelManifest::parse_and_validate(mlx_toml)?;
        let entry = manifest.find("qwen3-0.6b-mlx")?;
        assert_eq!(entry.format, ModelFormat::MlxBundle);
        assert_eq!(entry.format.to_string(), "mlx_bundle");
        assert_eq!(entry.installed_name(), "qwen3-0.6b-mlx");
        assert!(entry.is_archive_download());

        let bad_url = mlx_toml.replace("qwen3-0.6b-mlx.tar.gz", "model.safetensors");
        assert!(matches!(
            ModelManifest::parse_and_validate(&bad_url),
            Err(FetchError::ManifestValidation { field: "url", .. })
        ));
        Ok(())
    }
}
