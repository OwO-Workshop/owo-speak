# `owo-core`

Foundational domain types, fail-closed filesystem primitives, in-memory hygiene wrappers, and AEAD encryption-at-rest for **OwO Speak** (`aarch64-apple-darwin` exclusively, zero networking crates).

## Modules

- `error`: Typed [`OwoError`] and [`OwoResult`] covering config, domain, filesystem, memory, crypto, and key-provider failures.
- `domain`: Canonical types from `GLOSSARY.md` (`SpeakConfig`, `DictionaryEntry`, `SnippetEntry`, `TranscriptRecord`, `TranscriptSegment`, `SpeakerLabel`, `SessionMode`, `AppContext`) with bounded validation, redacted `Debug`, and drop zeroization.
- `fs`: Fail-closed `0700`/`0600` directory and file primitives (`ensure_private_dir`, `validate_safe_subpath`, `StagedPrivateFile`, `atomic_write_private`, `read_bounded_private`) using `O_NOFOLLOW`, `openat`, `O_NONBLOCK`, and RAII cleanup guards.
- `memory`: Zeroizing redacted containers (`SensitiveText`, `SensitiveBytes`, `SensitivePcm`), non-reallocating `FixedBuffer<T>`, and `disable_core_dumps()` (`setrlimit(RLIMIT_CORE, 0)`).
- `crypto`: `owoe-v1` `AES-256-GCM` AEAD envelope (`OWOE` magic, version, alg ID, key ID, OS CSPRNG 96-bit nonce, and mandatory `(format_version, alg_id, key_id, record_id)` AAD), plus the `KeyProvider` seam.

## Seams

- **Key storage (`KeyProvider`):** Real adapter is `KeychainKeyProvider` (macOS Data Protection Keychain via `Security.framework` with `kSecUseDataProtectionKeychain = true`, `kSecAttrAccessibleWhenUnlockedThisDeviceOnly`, `kSecAttrSynchronizable = false`); sim adapter is `InMemoryKeyProvider` for deterministic headless CI tests.
- **Filesystem (`fs`):** Operates strictly under caller-supplied root directories; tests isolate under `CARGO_TARGET_TMPDIR` (never `/tmp`).
- **Entropy (`getrandom`):** OS CSPRNG for 256-bit master keys, 96-bit AEAD nonces, and unguessable staging filenames.
