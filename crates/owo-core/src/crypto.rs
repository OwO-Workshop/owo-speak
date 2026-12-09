//! AEAD encryption-at-rest (`owoe-v1` `AES-256-GCM`) and macOS Data Protection Keychain provider.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use secrecy::{ExposeSecret, SecretBox};
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::domain::validate_single_line_text;
use crate::error::{OwoError, OwoResult};
use crate::memory::SensitiveBytes;

/// 4-byte envelope magic identifying canonical OwO encrypted records (`owoe-v1`).
pub const ENVELOPE_MAGIC: [u8; 4] = *b"OWOE";
/// Legacy 4-byte magic rejected fail-closed so pre-migration `OWOT` files cannot be misparsed.
const LEGACY_OWOT_MAGIC: [u8; 4] = *b"OWOT";
/// Current binary envelope schema version (v1: `AES-256-GCM` + version/alg/key_id/record_id AAD).
pub const ENVELOPE_FORMAT_VERSION: u16 = 1;
/// Algorithm identifier byte for `AES-256-GCM` inside the `owoe-v1` header.
pub const ENVELOPE_ALG_AES_256_GCM: u8 = 1;
/// Default key identifier byte for `owoe-v1` envelopes (reserved for future key rotation).
pub const ENVELOPE_KEY_ID_DEFAULT: u8 = 1;
/// AES-256-GCM nonce length in bytes (96 bits per NIST SP 800-38D).
pub const NONCE_LEN: usize = 12;
/// AES-256-GCM authentication tag length in bytes (128 bits per NIST SP 800-38D).
pub const TAG_LEN: usize = 16;
/// Master symmetric key length in bytes (256 bits for `AES-256-GCM`).
pub const MASTER_KEY_LEN: usize = 32;
/// Byte offset of the 2-byte big-endian `format_version` field (immediately after 4-byte magic).
const ENVELOPE_VERSION_OFFSET: usize = 4;
/// Byte offset of the 1-byte cipher algorithm ID field.
const ENVELOPE_ALG_OFFSET: usize = 6;
/// Byte offset of the 1-byte key ID field.
const ENVELOPE_KEY_ID_OFFSET: usize = 7;
/// Byte offset of the 12-byte CSPRNG nonce (`magic` + `format_version` + `alg_id` + `key_id`).
const ENVELOPE_NONCE_OFFSET: usize = 8;
/// Fixed envelope header byte length (`magic` + `format_version` + `alg_id` + `key_id` + `nonce`).
pub const ENVELOPE_HEADER_LEN: usize = ENVELOPE_NONCE_OFFSET + NONCE_LEN;
/// Minimum valid envelope byte length (header + 16-byte tag for empty plaintext).
pub const MIN_ENVELOPE_LEN: usize = ENVELOPE_HEADER_LEN + TAG_LEN;
/// Default macOS Keychain service identifier for OwO Speak.
pub const DEFAULT_KEYCHAIN_SERVICE: &str = "dev.constdecimalserrno.owo-speak";
/// Default macOS Keychain account identifier for the transcript master key.
pub const DEFAULT_KEYCHAIN_ACCOUNT: &str = "transcript-master-key-v1";
/// Default macOS Keychain account identifier for the isolated feedback vault master key.
pub const DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT: &str = "feedback-master-key-v1";

/// Maximum allowed byte length for a record ID bound into AEAD AAD (256 bytes accommodates
/// namespaced store IDs like `transcript:<id>` or `index:v1`).
const MAX_AAD_RECORD_ID_BYTES: usize = 256;
/// Maximum allowed character length for Keychain service and account names (128 chars covers
/// reverse-DNS bundle/service identifiers cleanly).
const MAX_KEYCHAIN_IDENT_CHARS: usize = 128;
/// Domain-separation prefix for `owoe-v1` AEAD Associated Authenticated Data.
const AAD_DOMAIN_PREFIX: &[u8; 8] = b"OWOE-AAD";
/// Redaction sentinel emitted by `Debug` and `Display`.
const REDACTED: &str = "[REDACTED]";

/// Fills `dest` with cryptographically secure random bytes from the OS CSPRNG (`getrandom`).
pub(crate) fn fill_random(dest: &mut [u8]) -> OwoResult<()> {
    getrandom::fill(dest).map_err(|err| OwoError::RandomGenerationFailed {
        os_error: err.raw_os_error(),
    })
}

/// Zeroizing, heap-pinned 256-bit symmetric master key whose `Debug` and `Display` emit
/// `[REDACTED]`.
///
/// Storing the 32-byte array inside `SecretBox<[u8; 32]>` pins key material on the heap so
/// moving `MasterKey` by value only moves an 8-byte pointer and never leaves unzeroed copies
/// across stack frames.
pub struct MasterKey {
    bytes: SecretBox<[u8; MASTER_KEY_LEN]>,
}

impl MasterKey {
    /// Generates a fresh 256-bit key directly into a zeroizing heap box from the OS CSPRNG.
    pub fn generate() -> OwoResult<Self> {
        let mut boxed = Box::new([0_u8; MASTER_KEY_LEN]);
        if let Err(err) = fill_random(boxed.as_mut()) {
            boxed.zeroize();
            return Err(err);
        }
        Ok(Self {
            bytes: SecretBox::new(boxed),
        })
    }

    /// Wraps an existing 32-byte key array in a zeroizing heap box.
    ///
    /// Note: callers holding a stack copy should prefer [`MasterKey::from_slice`] or explicitly
    /// zeroize their source buffer after calling this constructor.
    pub fn from_bytes(mut bytes: [u8; MASTER_KEY_LEN]) -> Self {
        let boxed = Box::new(bytes);
        bytes.zeroize();
        Self {
            bytes: SecretBox::new(boxed),
        }
    }

    /// Validates exact 32-byte length and copies `slice` directly into a zeroizing heap box.
    pub fn from_slice(slice: &[u8]) -> OwoResult<Self> {
        if slice.len() != MASTER_KEY_LEN {
            return Err(OwoError::InvalidKeyLength {
                actual: slice.len(),
                expected: MASTER_KEY_LEN,
            });
        }
        let mut boxed = Box::new([0_u8; MASTER_KEY_LEN]);
        boxed.copy_from_slice(slice);
        Ok(Self {
            bytes: SecretBox::new(boxed),
        })
    }

    /// Exposes the raw 32-byte key material to authorized cryptographic callers.
    pub fn expose_bytes(&self) -> &[u8; MASTER_KEY_LEN] {
        self.bytes.expose_secret()
    }

    /// Clones the key material directly into a new heap-pinned zeroizing [`MasterKey`].
    pub fn clone_key(&self) -> Self {
        let mut boxed = Box::new([0_u8; MASTER_KEY_LEN]);
        boxed.copy_from_slice(self.expose_bytes());
        Self {
            bytes: SecretBox::new(boxed),
        }
    }
}

impl ZeroizeOnDrop for MasterKey {}

impl fmt::Debug for MasterKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

impl fmt::Display for MasterKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

/// Encrypts `plaintext` with `owoe-v1` `AES-256-GCM`, a fresh CSPRNG 96-bit nonce,
/// and mandatory AAD binding `(format_version, alg_id, key_id, record_id)`.
pub fn encrypt_record(key: &MasterKey, record_id: &str, plaintext: &[u8]) -> OwoResult<Vec<u8>> {
    let aad = build_aad(
        record_id,
        ENVELOPE_FORMAT_VERSION,
        ENVELOPE_ALG_AES_256_GCM,
        ENVELOPE_KEY_ID_DEFAULT,
    )?;
    let mut nonce_bytes = [0_u8; NONCE_LEN];
    fill_random(&mut nonce_bytes)?;

    let cipher = Aes256Gcm::new(key.expose_bytes().into());
    let nonce = Nonce::from(nonce_bytes);
    let ciphertext = cipher
        .encrypt(
            &nonce,
            Payload {
                msg: plaintext,
                aad: &aad,
            },
        )
        .map_err(|_| OwoError::EncryptionFailed)?;

    let total_len =
        ENVELOPE_HEADER_LEN
            .checked_add(ciphertext.len())
            .ok_or(OwoError::ArithmeticOverflow {
                context: "encrypted envelope size",
            })?;
    let mut envelope = Vec::with_capacity(total_len);
    envelope.extend_from_slice(&ENVELOPE_MAGIC);
    envelope.extend_from_slice(&ENVELOPE_FORMAT_VERSION.to_be_bytes());
    envelope.push(ENVELOPE_ALG_AES_256_GCM);
    envelope.push(ENVELOPE_KEY_ID_DEFAULT);
    envelope.extend_from_slice(&nonce_bytes);
    envelope.extend_from_slice(&ciphertext);
    Ok(envelope)
}

/// Parsed fields of a structurally validated `owoe-v1` envelope header.
struct ParsedEnvelope<'a> {
    format_version: u16,
    alg_id: u8,
    key_id: u8,
    nonce: [u8; NONCE_LEN],
    ciphertext: &'a [u8],
}

/// Decrypts and authenticates an `owoe-v1` encrypted envelope, verifying magic,
/// format version, algorithm ID, key ID, GCM tag, and header+`record_id` AAD.
pub fn decrypt_record(
    key: &MasterKey,
    record_id: &str,
    envelope: &[u8],
) -> OwoResult<SensitiveBytes> {
    let parsed = parse_envelope(envelope)?;
    if parsed.format_version != ENVELOPE_FORMAT_VERSION {
        return Err(OwoError::UnsupportedFormatVersion {
            found: parsed.format_version,
            expected: ENVELOPE_FORMAT_VERSION,
        });
    }
    if parsed.alg_id != ENVELOPE_ALG_AES_256_GCM {
        return Err(OwoError::InvalidEnvelope {
            reason: "unsupported envelope cipher algorithm",
        });
    }
    if parsed.key_id != ENVELOPE_KEY_ID_DEFAULT {
        return Err(OwoError::InvalidEnvelope {
            reason: "unsupported envelope key id",
        });
    }

    let aad = build_aad(
        record_id,
        parsed.format_version,
        parsed.alg_id,
        parsed.key_id,
    )?;
    let cipher = Aes256Gcm::new(key.expose_bytes().into());
    let nonce = Nonce::from(parsed.nonce);
    let plaintext = cipher
        .decrypt(
            &nonce,
            Payload {
                msg: parsed.ciphertext,
                aad: &aad,
            },
        )
        .map_err(|_| OwoError::DecryptionFailed)?;

    Ok(SensitiveBytes::new(plaintext))
}

/// Parses and structurally validates the fixed `owoe-v1` binary envelope header.
fn parse_envelope(envelope: &[u8]) -> OwoResult<ParsedEnvelope<'_>> {
    if envelope.len() >= ENVELOPE_VERSION_OFFSET
        && envelope[..ENVELOPE_VERSION_OFFSET] == LEGACY_OWOT_MAGIC
    {
        return Err(OwoError::InvalidEnvelope {
            reason: "legacy OWOT (ChaCha20-Poly1305) envelope is unsupported; migrate to owoe-v1 AES-256-GCM",
        });
    }
    if envelope.len() < MIN_ENVELOPE_LEN {
        return Err(OwoError::InvalidEnvelope {
            reason: "envelope shorter than minimum header plus authentication tag",
        });
    }
    if envelope[..ENVELOPE_VERSION_OFFSET] != ENVELOPE_MAGIC {
        return Err(OwoError::InvalidEnvelope {
            reason: "invalid envelope magic header",
        });
    }
    let format_version = u16::from_be_bytes([
        envelope[ENVELOPE_VERSION_OFFSET],
        envelope[ENVELOPE_VERSION_OFFSET + 1],
    ]);
    let alg_id = envelope[ENVELOPE_ALG_OFFSET];
    let key_id = envelope[ENVELOPE_KEY_ID_OFFSET];
    let mut nonce = [0_u8; NONCE_LEN];
    nonce.copy_from_slice(&envelope[ENVELOPE_NONCE_OFFSET..ENVELOPE_HEADER_LEN]);
    let ciphertext = &envelope[ENVELOPE_HEADER_LEN..];
    Ok(ParsedEnvelope {
        format_version,
        alg_id,
        key_id,
        nonce,
        ciphertext,
    })
}

/// Constructs canonical domain-separated AAD binding `(format_version, alg_id, key_id, record_id)`.
fn build_aad(record_id: &str, format_version: u16, alg_id: u8, key_id: u8) -> OwoResult<Vec<u8>> {
    if record_id.is_empty() || record_id.len() > MAX_AAD_RECORD_ID_BYTES {
        return Err(OwoError::InvalidDomainValue {
            field: "record_id",
            reason: format!("record_id byte length must be in 1..={MAX_AAD_RECORD_ID_BYTES}"),
        });
    }
    if record_id.contains('\0') {
        return Err(OwoError::InvalidDomainValue {
            field: "record_id",
            reason: "record_id must not contain NUL bytes".to_owned(),
        });
    }
    let id_len = u32::try_from(record_id.len()).map_err(|_| OwoError::ArithmeticOverflow {
        context: "AAD record_id length",
    })?;
    let mut aad = Vec::with_capacity(AAD_DOMAIN_PREFIX.len() + 2 + 1 + 1 + 4 + record_id.len());
    aad.extend_from_slice(AAD_DOMAIN_PREFIX);
    aad.extend_from_slice(&format_version.to_be_bytes());
    aad.push(alg_id);
    aad.push(key_id);
    aad.extend_from_slice(&id_len.to_be_bytes());
    aad.extend_from_slice(record_id.as_bytes());
    Ok(aad)
}

/// Storage contract for retrieving, creating, and deleting the 256-bit master key.
pub trait KeyProvider: Send + Sync {
    /// Loads the existing master key, or generates and persists one atomically if absent.
    fn get_or_create_key(&self) -> OwoResult<MasterKey>;
    /// Loads the master key if present, returning `Ok(None)` when absent.
    fn load_key(&self) -> OwoResult<Option<MasterKey>>;
    /// Deletes the stored master key (idempotent if already absent).
    fn delete_key(&self) -> OwoResult<()>;
}

/// Ephemeral zeroizing in-memory [`KeyProvider`] for deterministic headless CI tests.
#[derive(Default)]
pub struct InMemoryKeyProvider {
    key: Mutex<Option<MasterKey>>,
}

impl InMemoryKeyProvider {
    /// Creates an empty in-memory key provider.
    pub fn new() -> Self {
        Self {
            key: Mutex::new(None),
        }
    }
}

impl fmt::Debug for InMemoryKeyProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("InMemoryKeyProvider([REDACTED])")
    }
}

impl KeyProvider for InMemoryKeyProvider {
    fn get_or_create_key(&self) -> OwoResult<MasterKey> {
        let mut guard = self.key.lock().map_err(|_| OwoError::KeyProviderFailed {
            operation: "in_memory_lock",
            status: None,
        })?;
        if let Some(existing) = guard.as_ref() {
            return Ok(existing.clone_key());
        }
        let created = MasterKey::generate()?;
        let copy = created.clone_key();
        *guard = Some(created);
        Ok(copy)
    }

    fn load_key(&self) -> OwoResult<Option<MasterKey>> {
        let guard = self.key.lock().map_err(|_| OwoError::KeyProviderFailed {
            operation: "in_memory_lock",
            status: None,
        })?;
        Ok(guard.as_ref().map(MasterKey::clone_key))
    }

    fn delete_key(&self) -> OwoResult<()> {
        let mut guard = self.key.lock().map_err(|_| OwoError::KeyProviderFailed {
            operation: "in_memory_lock",
            status: None,
        })?;
        *guard = None;
        Ok(())
    }
}

/// Production macOS Data Protection Keychain [`KeyProvider`].
///
/// Stores keys exclusively in the macOS Data Protection Keychain with
/// `kSecUseDataProtectionKeychain = true`, `kSecAttrAccessibleWhenUnlockedThisDeviceOnly`,
/// and `kSecAttrSynchronizable = false` (hardware-bound, zero iCloud sync, zero plaintext files).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeychainKeyProvider {
    service: String,
    account: String,
}

impl KeychainKeyProvider {
    /// Constructs a validated [`KeychainKeyProvider`] for the given service and account names.
    pub fn new(service: impl Into<String>, account: impl Into<String>) -> OwoResult<Self> {
        let service = service.into();
        let account = account.into();
        validate_single_line_text("service", &service, MAX_KEYCHAIN_IDENT_CHARS, true)?;
        validate_single_line_text("account", &account, MAX_KEYCHAIN_IDENT_CHARS, true)?;
        Ok(Self { service, account })
    }

    /// Constructs the canonical OwO Speak Keychain provider.
    pub fn default_speak() -> Self {
        Self {
            service: DEFAULT_KEYCHAIN_SERVICE.to_owned(),
            account: DEFAULT_KEYCHAIN_ACCOUNT.to_owned(),
        }
    }

    /// Constructs the isolated OwO Speak feedback vault Keychain provider (`feedback-master-key-v1`).
    ///
    /// Isolating the feedback key from [`Self::default_speak`] ensures Tier-2 crypto-shredding
    /// (`purge`) destroys feedback ciphertext without touching normal transcripts.
    pub fn default_feedback() -> Self {
        Self {
            service: DEFAULT_KEYCHAIN_SERVICE.to_owned(),
            account: DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT.to_owned(),
        }
    }

    /// Returns the configured Keychain service identifier.
    pub fn service(&self) -> &str {
        &self.service
    }

    /// Returns the configured Keychain account identifier.
    pub fn account(&self) -> &str {
        &self.account
    }
}

/// Process-scoped zeroizing in-memory cache of loaded Keychain master keys keyed by
/// `(service, account)`.
///
/// Reduces repeated macOS Login Keychain ACL checks across store/vocabulary opens from 6–10
/// prompts per process launch down to at most one while keeping keys strictly in zeroized RAM
/// and evicting immediately on [`KeyProvider::delete_key`].
#[derive(Default)]
struct KeychainKeyCache {
    entries: Mutex<HashMap<(String, String), MasterKey>>,
}

impl KeychainKeyCache {
    fn get(&self, service: &str, account: &str) -> Option<MasterKey> {
        let guard = self.entries.lock().ok()?;
        guard
            .get(&(service.to_owned(), account.to_owned()))
            .map(MasterKey::clone_key)
    }

    fn insert(&self, service: &str, account: &str, key: &MasterKey) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.insert((service.to_owned(), account.to_owned()), key.clone_key());
        }
    }

    fn remove(&self, service: &str, account: &str) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.remove(&(service.to_owned(), account.to_owned()));
        }
    }
}

fn process_keychain_cache() -> &'static KeychainKeyCache {
    static CACHE: OnceLock<KeychainKeyCache> = OnceLock::new();
    CACHE.get_or_init(KeychainKeyCache::default)
}

impl KeyProvider for KeychainKeyProvider {
    fn get_or_create_key(&self) -> OwoResult<MasterKey> {
        if let Some(existing) = self.load_key()? {
            return Ok(existing);
        }
        let generated = MasterKey::generate()?;
        match keychain_ffi::add_generic_password(
            &self.service,
            &self.account,
            generated.expose_bytes(),
        ) {
            Ok(()) => {
                process_keychain_cache().insert(&self.service, &self.account, &generated);
                Ok(generated)
            }
            // Handle concurrent first-launch creation by reloading the winning item.
            Err(OwoError::KeyProviderFailed {
                status: Some(keychain_ffi::ERR_SEC_DUPLICATE_ITEM),
                ..
            }) => self.load_key()?.ok_or(OwoError::KeyProviderFailed {
                operation: "SecItemCopyMatching_after_duplicate",
                status: Some(keychain_ffi::ERR_SEC_ITEM_NOT_FOUND),
            }),
            Err(err) => Err(err),
        }
    }

    fn load_key(&self) -> OwoResult<Option<MasterKey>> {
        if let Some(cached) = process_keychain_cache().get(&self.service, &self.account) {
            return Ok(Some(cached));
        }
        let loaded = keychain_ffi::copy_generic_password(&self.service, &self.account)?;
        if let Some(ref key) = loaded {
            process_keychain_cache().insert(&self.service, &self.account, key);
        }
        Ok(loaded)
    }

    fn delete_key(&self) -> OwoResult<()> {
        process_keychain_cache().remove(&self.service, &self.account);
        keychain_ffi::delete_generic_password(&self.service, &self.account)
    }
}

/// Narrow FFI bridge to macOS `Security.framework` and `CoreFoundation.framework`
/// configured strictly for Data Protection Keychain storage.
mod keychain_ffi {
    use super::*;

    type CfTypeRef = *const c_void;
    type CfStringRef = *const c_void;
    type CfDataRef = *const c_void;
    type CfMutableDataRef = *mut c_void;
    type CfDictionaryRef = *const c_void;
    type CfMutableDictionaryRef = *mut c_void;
    type CfBooleanRef = *const c_void;
    type CfAllocatorRef = *const c_void;
    type CfIndex = isize;
    type CfTypeId = usize;
    type CfStringEncoding = u32;
    type OsStatus = i32;

    /// CoreFoundation UTF-8 encoding tag (`kCFStringEncodingUTF8`).
    const CF_STRING_ENCODING_UTF8: CfStringEncoding = 0x0800_0100;
    /// Security.framework `errSecSuccess` (`SecBase.h`).
    const ERR_SEC_SUCCESS: OsStatus = 0;
    /// Security.framework `errSecDuplicateItem` (`SecBase.h`).
    pub(super) const ERR_SEC_DUPLICATE_ITEM: OsStatus = -25299;
    /// Security.framework `errSecItemNotFound` (`SecBase.h`).
    pub(super) const ERR_SEC_ITEM_NOT_FOUND: OsStatus = -25300;
    /// Security.framework `errSecInteractionNotAllowed` (`SecBase.h`).
    const ERR_SEC_INTERACTION_NOT_ALLOWED: OsStatus = -25308;
    /// Security.framework `errSecMissingEntitlement` (`SecBase.h`).
    const ERR_SEC_MISSING_ENTITLEMENT: OsStatus = -34018;

    #[repr(C)]
    struct CfOpaque {
        _private: [u8; 0],
    }

    // SAFETY: External symbol signatures match Apple's macOS SDK `CoreFoundation.framework` headers.
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFAllocatorDefault: CfAllocatorRef;
        static kCFBooleanTrue: CfBooleanRef;
        static kCFBooleanFalse: CfBooleanRef;
        static kCFTypeDictionaryKeyCallBacks: CfOpaque;
        static kCFTypeDictionaryValueCallBacks: CfOpaque;

        fn CFDictionaryCreateMutable(
            allocator: CfAllocatorRef,
            capacity: CfIndex,
            key_callbacks: *const CfOpaque,
            value_callbacks: *const CfOpaque,
        ) -> CfMutableDictionaryRef;
        fn CFDictionarySetValue(
            dict: CfMutableDictionaryRef,
            key: *const c_void,
            value: *const c_void,
        );
        fn CFStringCreateWithBytes(
            alloc: CfAllocatorRef,
            bytes: *const u8,
            num_bytes: CfIndex,
            encoding: CfStringEncoding,
            is_external_representation: u8,
        ) -> CfStringRef;
        fn CFDataCreateMutable(allocator: CfAllocatorRef, capacity: CfIndex) -> CfMutableDataRef;
        fn CFDataAppendBytes(the_data: CfMutableDataRef, bytes: *const u8, length: CfIndex);
        fn CFDataGetMutableBytePtr(the_data: CfMutableDataRef) -> *mut u8;
        fn CFDataGetLength(data: CfDataRef) -> CfIndex;
        fn CFDataGetBytePtr(data: CfDataRef) -> *const u8;
        fn CFDataGetTypeID() -> CfTypeId;
        fn CFGetTypeID(cf: CfTypeRef) -> CfTypeId;
        fn CFGetRetainCount(cf: CfTypeRef) -> CfIndex;
        fn CFRelease(cf: CfTypeRef);
    }

    // SAFETY: External symbol signatures match Apple's macOS SDK `Security.framework` (`SecItem.h`).
    #[link(name = "Security", kind = "framework")]
    unsafe extern "C" {
        static kSecClass: CfStringRef;
        static kSecClassGenericPassword: CfStringRef;
        static kSecAttrService: CfStringRef;
        static kSecAttrAccount: CfStringRef;
        static kSecValueData: CfStringRef;
        static kSecReturnData: CfStringRef;
        static kSecMatchLimit: CfStringRef;
        static kSecMatchLimitOne: CfStringRef;
        static kSecUseDataProtectionKeychain: CfStringRef;
        static kSecAttrAccessible: CfStringRef;
        static kSecAttrAccessibleWhenUnlockedThisDeviceOnly: CfStringRef;
        static kSecAttrSynchronizable: CfStringRef;

        fn SecItemAdd(attributes: CfDictionaryRef, result: *mut CfTypeRef) -> OsStatus;
        fn SecItemCopyMatching(query: CfDictionaryRef, result: *mut CfTypeRef) -> OsStatus;
        fn SecItemDelete(query: CfDictionaryRef) -> OsStatus;
    }

    /// RAII ownership guard calling `CFRelease` on any CoreFoundation object we create or retain.
    struct CfOwned(NonNull<c_void>);

    impl CfOwned {
        fn new(ptr: *const c_void, operation: &'static str) -> OwoResult<Self> {
            NonNull::new(ptr.cast_mut())
                .ok_or(OwoError::KeyProviderFailed {
                    operation,
                    status: None,
                })
                .map(Self)
        }

        fn as_ptr(&self) -> *const c_void {
            self.0.as_ptr().cast_const()
        }

        fn as_mut_ptr(&self) -> *mut c_void {
            self.0.as_ptr()
        }
    }

    impl Drop for CfOwned {
        fn drop(&mut self) {
            // SAFETY: `self.0` was created or returned retained by CoreFoundation/Security
            // and is released exactly once here on drop.
            unsafe {
                CFRelease(self.as_ptr());
            }
        }
    }

    /// Creates an owned `CFString` from a UTF-8 Rust `&str`.
    fn create_cf_string(text: &str) -> OwoResult<CfOwned> {
        let len = CfIndex::try_from(text.len()).map_err(|_| OwoError::ArithmeticOverflow {
            context: "CFString byte length",
        })?;
        // SAFETY: `text.as_ptr()` is valid for `len` UTF-8 bytes during `CFStringCreateWithBytes`,
        // which copies the bytes into a newly allocated owned `CFString`.
        let ptr = unsafe {
            CFStringCreateWithBytes(
                kCFAllocatorDefault,
                text.as_ptr(),
                len,
                CF_STRING_ENCODING_UTF8,
                0,
            )
        };
        CfOwned::new(ptr, "CFStringCreateWithBytes")
    }

    /// Creates an owned `CFMutableData` containing `bytes` so we can volatile-zero it before release.
    fn create_cf_mutable_data(bytes: &[u8]) -> OwoResult<CfOwned> {
        let len = CfIndex::try_from(bytes.len()).map_err(|_| OwoError::ArithmeticOverflow {
            context: "CFMutableData byte length",
        })?;
        // SAFETY: `kCFAllocatorDefault` is valid and `len >= 0` is a valid initial capacity.
        let ptr = unsafe { CFDataCreateMutable(kCFAllocatorDefault, len) };
        let owned = CfOwned::new(ptr.cast_const(), "CFDataCreateMutable")?;
        // SAFETY: `owned` is a valid `CFMutableDataRef` and `bytes.as_ptr()` is valid for `len` bytes.
        unsafe {
            CFDataAppendBytes(owned.as_mut_ptr(), bytes.as_ptr(), len);
        }
        Ok(owned)
    }

    /// Volatile-zeroes an exclusively retained `CFMutableData` buffer before `CFRelease`.
    fn zeroize_cf_mutable_data(data: &CfOwned) {
        // SAFETY: `data` is a `CFMutableDataRef` we allocated; we check `CFGetRetainCount == 1`
        // to ensure exclusive ownership and bounds-check `len` before writing zeroes.
        unsafe {
            if CFGetRetainCount(data.as_ptr()) == 1 {
                let len = CFDataGetLength(data.as_ptr());
                let ptr = CFDataGetMutableBytePtr(data.as_mut_ptr());
                if !ptr.is_null()
                    && let Ok(len_usize) = usize::try_from(len)
                    && len_usize > 0
                {
                    let slice = std::slice::from_raw_parts_mut(ptr, len_usize);
                    slice.zeroize();
                }
            }
        }
    }

    /// Returns `true` ONLY when macOS Data Protection Keychain returns `errSecMissingEntitlement`
    /// (`-34018`, expected on ad-hoc signed local builds) so writes can fall back to the standard
    /// macOS Login Keychain while preserving `WhenUnlockedThisDeviceOnly` and zero iCloud sync.
    pub(super) const fn should_fallback_to_login_keychain(status: OsStatus) -> bool {
        status == ERR_SEC_MISSING_ENTITLEMENT
    }

    /// Returns `true` when a Data Protection Keychain lookup/delete returns `-34018` or
    /// `errSecItemNotFound` (`-25300`), allowing reads/deletes to find keys written to the
    /// standard macOS Login Keychain by ad-hoc builds while still failing closed on auth/lock errors.
    pub(super) const fn should_fallback_lookup_to_login_keychain(status: OsStatus) -> bool {
        status == ERR_SEC_MISSING_ENTITLEMENT || status == ERR_SEC_ITEM_NOT_FOUND
    }

    /// Returns `true` when a Data Protection Keychain delete should also purge any matching item
    /// in the standard macOS Login Keychain (`errSecSuccess`, `-34018`, or `errSecItemNotFound`),
    /// while still failing closed on auth/lock errors.
    pub(super) const fn should_also_delete_login_keychain(status: OsStatus) -> bool {
        status == ERR_SEC_SUCCESS || should_fallback_lookup_to_login_keychain(status)
    }

    /// Builds the common Keychain query dictionary for `(service, account)`.
    fn build_base_query(
        service: &str,
        account: &str,
        use_data_protection: bool,
    ) -> OwoResult<CfOwned> {
        // SAFETY: `kCFTypeDictionaryKeyCallBacks` and `kCFTypeDictionaryValueCallBacks` are
        // immutable static callback tables exported by CoreFoundation.
        let dict_ptr = unsafe {
            CFDictionaryCreateMutable(
                kCFAllocatorDefault,
                0,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            )
        };
        let dict = CfOwned::new(dict_ptr.cast_const(), "CFDictionaryCreateMutable")?;
        let cf_service = create_cf_string(service)?;
        let cf_account = create_cf_string(account)?;

        // SAFETY: `dict` is a valid mutable `CFDictionary` created with standard retain/release
        // callbacks; every key and value is a valid CoreFoundation object retained by the dict.
        unsafe {
            CFDictionarySetValue(dict.as_mut_ptr(), kSecClass, kSecClassGenericPassword);
            CFDictionarySetValue(dict.as_mut_ptr(), kSecAttrService, cf_service.as_ptr());
            CFDictionarySetValue(dict.as_mut_ptr(), kSecAttrAccount, cf_account.as_ptr());
            if use_data_protection {
                CFDictionarySetValue(
                    dict.as_mut_ptr(),
                    kSecUseDataProtectionKeychain,
                    kCFBooleanTrue,
                );
            }
            CFDictionarySetValue(dict.as_mut_ptr(), kSecAttrSynchronizable, kCFBooleanFalse);
        }

        Ok(dict)
    }

    /// Stores `key_bytes` in the macOS Keychain (`WhenUnlockedThisDeviceOnly`), preferring Data
    /// Protection Keychain and falling back to Login Keychain only on `-34018`.
    pub(super) fn add_generic_password(
        service: &str,
        account: &str,
        key_bytes: &[u8; MASTER_KEY_LEN],
    ) -> OwoResult<()> {
        let status = add_generic_password_with_mode(service, account, key_bytes, true)?;
        let final_status = if should_fallback_to_login_keychain(status) {
            add_generic_password_with_mode(service, account, key_bytes, false)?
        } else {
            status
        };
        if final_status == ERR_SEC_SUCCESS {
            Ok(())
        } else {
            Err(map_osstatus("SecItemAdd", final_status))
        }
    }

    fn add_generic_password_with_mode(
        service: &str,
        account: &str,
        key_bytes: &[u8; MASTER_KEY_LEN],
        use_data_protection: bool,
    ) -> OwoResult<OsStatus> {
        let query = build_base_query(service, account, use_data_protection)?;
        let cf_data = create_cf_mutable_data(key_bytes)?;

        // SAFETY: `query` is a valid mutable `CFDictionary`; keys and values are valid
        // Security.framework / CoreFoundation objects retained for the duration of `SecItemAdd`.
        let status = unsafe {
            CFDictionarySetValue(
                query.as_mut_ptr(),
                kSecAttrAccessible,
                kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
            );
            CFDictionarySetValue(query.as_mut_ptr(), kSecValueData, cf_data.as_ptr());
            SecItemAdd(query.as_ptr(), std::ptr::null_mut())
        };

        // Drop `query` first so `cf_data` drops back to retain count 1, then volatile-zero it.
        drop(query);
        zeroize_cf_mutable_data(&cf_data);
        drop(cf_data);

        Ok(status)
    }

    /// Loads the stored 256-bit key from the macOS Keychain, returning `Ok(None)` if absent.
    pub(super) fn copy_generic_password(
        service: &str,
        account: &str,
    ) -> OwoResult<Option<MasterKey>> {
        let (status, result) = copy_generic_password_with_mode(service, account, true)?;
        let (status, result) = if should_fallback_lookup_to_login_keychain(status) {
            copy_generic_password_with_mode(service, account, false)?
        } else {
            (status, result)
        };

        if status == ERR_SEC_ITEM_NOT_FOUND {
            return Ok(None);
        }
        if status != ERR_SEC_SUCCESS {
            return Err(map_osstatus("SecItemCopyMatching", status));
        }

        let owned = CfOwned::new(result, "SecItemCopyMatching_result")?;

        // SAFETY: `owned` is a valid retained CoreFoundation object; we verify its runtime type
        // matches `CFDataGetTypeID()` before calling `CFDataGetLength` / `CFDataGetBytePtr`.
        let (byte_ptr, byte_len) = unsafe {
            if CFGetTypeID(owned.as_ptr()) != CFDataGetTypeID() {
                return Err(OwoError::KeyProviderFailed {
                    operation: "SecItemCopyMatching_type_check",
                    status: None,
                });
            }
            let len = CFDataGetLength(owned.as_ptr());
            let ptr = CFDataGetBytePtr(owned.as_ptr());
            (ptr, len)
        };

        let len_usize = usize::try_from(byte_len).map_err(|_| OwoError::KeyProviderFailed {
            operation: "CFDataGetLength",
            status: None,
        })?;
        if byte_ptr.is_null() {
            return Err(OwoError::InvalidKeyLength {
                actual: 0,
                expected: MASTER_KEY_LEN,
            });
        }

        // SAFETY: `byte_ptr` is non-null and points to `len_usize` valid immutable bytes owned
        // by `owned`, which stays alive for the duration of `slice`.
        let slice = unsafe { std::slice::from_raw_parts(byte_ptr, len_usize) };
        let key = MasterKey::from_slice(slice)?;
        Ok(Some(key))
    }

    fn copy_generic_password_with_mode(
        service: &str,
        account: &str,
        use_data_protection: bool,
    ) -> OwoResult<(OsStatus, CfTypeRef)> {
        let query = build_base_query(service, account, use_data_protection)?;
        let mut result: CfTypeRef = std::ptr::null();

        // SAFETY: `query` is a valid mutable `CFDictionary` and `result` is a valid out-pointer.
        // On `ERR_SEC_SUCCESS`, Security.framework transfers ownership of a retained `CFDataRef`.
        let status = unsafe {
            CFDictionarySetValue(query.as_mut_ptr(), kSecReturnData, kCFBooleanTrue);
            CFDictionarySetValue(query.as_mut_ptr(), kSecMatchLimit, kSecMatchLimitOne);
            SecItemCopyMatching(query.as_ptr(), &raw mut result)
        };
        Ok((status, result))
    }

    /// Deletes the stored key from both Data Protection and Login Keychains (idempotent when absent).
    pub(super) fn delete_generic_password(service: &str, account: &str) -> OwoResult<()> {
        let query = build_base_query(service, account, true)?;
        // SAFETY: `query` is a valid immutable view of our mutable `CFDictionary`.
        let status = unsafe { SecItemDelete(query.as_ptr()) };
        if !should_also_delete_login_keychain(status) {
            return Err(map_osstatus("SecItemDelete", status));
        }
        let fallback_query = build_base_query(service, account, false)?;
        // SAFETY: `fallback_query` is a valid immutable view of our mutable `CFDictionary`.
        let login_status = unsafe { SecItemDelete(fallback_query.as_ptr()) };
        if login_status == ERR_SEC_SUCCESS || login_status == ERR_SEC_ITEM_NOT_FOUND {
            Ok(())
        } else {
            Err(map_osstatus("SecItemDelete", login_status))
        }
    }

    /// Maps Security.framework `OSStatus` codes to typed [`OwoError`] variants.
    fn map_osstatus(operation: &'static str, status: OsStatus) -> OwoError {
        match status {
            ERR_SEC_MISSING_ENTITLEMENT => OwoError::KeyProviderUnavailable {
                status,
                reason:
                    "missing macOS Data Protection Keychain entitlement (binary must be signed)"
                        .to_owned(),
            },
            ERR_SEC_INTERACTION_NOT_ALLOWED => OwoError::KeyProviderUnavailable {
                status,
                reason: "macOS Keychain is locked or non-interactive".to_owned(),
            },
            _ => OwoError::KeyProviderFailed {
                operation,
                status: Some(status),
            },
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn map_osstatus_distinguishes_unavailable_from_generic_failure() {
            assert!(matches!(
                map_osstatus("SecItemCopyMatching", ERR_SEC_MISSING_ENTITLEMENT),
                OwoError::KeyProviderUnavailable {
                    status: ERR_SEC_MISSING_ENTITLEMENT,
                    ..
                }
            ));
            assert!(matches!(
                map_osstatus("SecItemCopyMatching", ERR_SEC_INTERACTION_NOT_ALLOWED),
                OwoError::KeyProviderUnavailable {
                    status: ERR_SEC_INTERACTION_NOT_ALLOWED,
                    ..
                }
            ));
            assert!(matches!(
                map_osstatus("SecItemAdd", ERR_SEC_DUPLICATE_ITEM),
                OwoError::KeyProviderFailed {
                    operation: "SecItemAdd",
                    status: Some(ERR_SEC_DUPLICATE_ITEM),
                }
            ));
        }

        #[test]
        fn login_keychain_fallback_triggers_only_on_missing_entitlement() {
            assert!(should_fallback_to_login_keychain(
                ERR_SEC_MISSING_ENTITLEMENT
            ));
            assert!(!should_fallback_to_login_keychain(ERR_SEC_SUCCESS));
            assert!(!should_fallback_to_login_keychain(ERR_SEC_ITEM_NOT_FOUND));
            assert!(!should_fallback_to_login_keychain(ERR_SEC_DUPLICATE_ITEM));
            assert!(!should_fallback_to_login_keychain(
                ERR_SEC_INTERACTION_NOT_ALLOWED
            ));
            assert!(!should_fallback_to_login_keychain(-25293));

            assert!(should_fallback_lookup_to_login_keychain(
                ERR_SEC_MISSING_ENTITLEMENT
            ));
            assert!(should_fallback_lookup_to_login_keychain(
                ERR_SEC_ITEM_NOT_FOUND
            ));
            assert!(!should_fallback_lookup_to_login_keychain(ERR_SEC_SUCCESS));
            assert!(!should_fallback_lookup_to_login_keychain(
                ERR_SEC_DUPLICATE_ITEM
            ));
            assert!(!should_fallback_lookup_to_login_keychain(
                ERR_SEC_INTERACTION_NOT_ALLOWED
            ));
            assert!(!should_fallback_lookup_to_login_keychain(-25293));

            assert!(should_also_delete_login_keychain(ERR_SEC_SUCCESS));
            assert!(should_also_delete_login_keychain(
                ERR_SEC_MISSING_ENTITLEMENT
            ));
            assert!(should_also_delete_login_keychain(ERR_SEC_ITEM_NOT_FOUND));
            assert!(!should_also_delete_login_keychain(
                ERR_SEC_INTERACTION_NOT_ALLOWED
            ));
            assert!(!should_also_delete_login_keychain(-25293));
        }

        #[test]
        fn keychain_key_cache_isolates_entries_and_evicts_on_remove() -> OwoResult<()> {
            let cache = KeychainKeyCache::default();
            let k1 = MasterKey::generate()?;
            let k2 = MasterKey::generate()?;

            assert!(cache.get("svc-a", "acct-1").is_none());
            cache.insert("svc-a", "acct-1", &k1);
            cache.insert("svc-b", "acct-1", &k2);

            let hit1 = cache
                .get("svc-a", "acct-1")
                .ok_or(OwoError::KeyProviderFailed {
                    operation: "cache_get_1",
                    status: None,
                })?;
            let hit2 = cache
                .get("svc-b", "acct-1")
                .ok_or(OwoError::KeyProviderFailed {
                    operation: "cache_get_2",
                    status: None,
                })?;
            assert_eq!(hit1.expose_bytes(), k1.expose_bytes());
            assert_eq!(hit2.expose_bytes(), k2.expose_bytes());

            cache.remove("svc-a", "acct-1");
            assert!(cache.get("svc-a", "acct-1").is_none());
            assert!(cache.get("svc-b", "acct-1").is_some());
            Ok(())
        }
    }
}
