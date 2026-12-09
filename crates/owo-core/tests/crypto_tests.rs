//! TDD tests for `owo_core::crypto` AEAD envelope, AAD binding, and key providers.

use aes_gcm::Aes256Gcm;
use owo_core::{
    ENVELOPE_ALG_AES_256_GCM, ENVELOPE_FORMAT_VERSION, ENVELOPE_HEADER_LEN,
    ENVELOPE_KEY_ID_DEFAULT, ENVELOPE_MAGIC, InMemoryKeyProvider, KeyProvider, KeychainKeyProvider,
    MASTER_KEY_LEN, MIN_ENVELOPE_LEN, MasterKey, OwoError, decrypt_record, encrypt_record,
};
use zeroize::ZeroizeOnDrop;

fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}

#[test]
fn cipher_and_master_key_zeroize_on_drop_and_pin_key_on_heap()
-> Result<(), Box<dyn std::error::Error>> {
    assert_zeroize_on_drop::<Aes256Gcm>();
    assert_zeroize_on_drop::<MasterKey>();

    let key = MasterKey::generate()?;
    let addr_before = key.expose_bytes().as_ptr();
    let moved_key = key;
    assert_eq!(moved_key.expose_bytes().as_ptr(), addr_before);
    Ok(())
}

#[test]
fn aead_encrypt_uses_unique_nonces_and_roundtrips_cleanly() -> Result<(), Box<dyn std::error::Error>>
{
    let provider = InMemoryKeyProvider::new();
    let key = provider.get_or_create_key()?;
    let plaintext = b"Meeting transcript: Me said ship it local-only.";

    let env1 = encrypt_record(&key, "rec-001", plaintext)?;
    let env2 = encrypt_record(&key, "rec-001", plaintext)?;

    assert_eq!(&env1[0..4], b"OWOE");
    assert_eq!(&env1[0..4], &ENVELOPE_MAGIC);
    assert_eq!(
        u16::from_be_bytes([env1[4], env1[5]]),
        ENVELOPE_FORMAT_VERSION
    );
    assert_eq!(env1[6], ENVELOPE_ALG_AES_256_GCM);
    assert_eq!(env1[7], ENVELOPE_KEY_ID_DEFAULT);
    assert_ne!(&env1[8..ENVELOPE_HEADER_LEN], &env2[8..ENVELOPE_HEADER_LEN]);
    assert_ne!(env1, env2);

    let dec1 = decrypt_record(&key, "rec-001", &env1)?;
    let dec2 = decrypt_record(&key, "rec-001", &env2)?;
    assert_eq!(dec1.expose(), plaintext);
    assert_eq!(dec2.expose(), plaintext);

    // Empty plaintext roundtrip works at the exact minimum envelope size.
    let empty_env = encrypt_record(&key, "rec-empty", b"")?;
    assert_eq!(empty_env.len(), MIN_ENVELOPE_LEN);
    let empty_dec = decrypt_record(&key, "rec-empty", &empty_env)?;
    assert!(empty_dec.is_empty());
    Ok(())
}

#[test]
fn aead_fails_closed_on_tampered_ciphertext_tag_version_truncation_and_swapped_aad()
-> Result<(), Box<dyn std::error::Error>> {
    let key = MasterKey::generate()?;
    let envelope = encrypt_record(&key, "rec-alpha", b"sensitive meeting notes")?;

    // 1. Tampered ciphertext byte.
    let mut tampered_ct = envelope.clone();
    tampered_ct[ENVELOPE_HEADER_LEN] ^= 0x01;
    assert!(matches!(
        decrypt_record(&key, "rec-alpha", &tampered_ct),
        Err(OwoError::DecryptionFailed)
    ));

    // 2. Tampered AES-256-GCM authentication tag (final byte).
    let mut tampered_tag = envelope.clone();
    let last_idx = tampered_tag.len() - 1;
    tampered_tag[last_idx] ^= 0x80;
    assert!(matches!(
        decrypt_record(&key, "rec-alpha", &tampered_tag),
        Err(OwoError::DecryptionFailed)
    ));

    // 3. Truncated envelope (below minimum header + tag).
    let truncated_short = &envelope[..MIN_ENVELOPE_LEN - 1];
    assert!(matches!(
        decrypt_record(&key, "rec-alpha", truncated_short),
        Err(OwoError::InvalidEnvelope { .. })
    ));

    // 4. Truncated ciphertext body (still >= MIN_ENVELOPE_LEN).
    let truncated_body = &envelope[..envelope.len() - 1];
    assert!(matches!(
        decrypt_record(&key, "rec-alpha", truncated_body),
        Err(OwoError::DecryptionFailed)
    ));

    // 5. Corrupted magic header.
    let mut bad_magic = envelope.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        decrypt_record(&key, "rec-alpha", &bad_magic),
        Err(OwoError::InvalidEnvelope { .. })
    ));

    // 6. Wrong format_version in header.
    let mut wrong_version = envelope.clone();
    let next_ver = (ENVELOPE_FORMAT_VERSION + 1).to_be_bytes();
    wrong_version[4] = next_ver[0];
    wrong_version[5] = next_ver[1];
    assert!(matches!(
        decrypt_record(&key, "rec-alpha", &wrong_version),
        Err(OwoError::UnsupportedFormatVersion { found, expected })
            if found == ENVELOPE_FORMAT_VERSION + 1 && expected == ENVELOPE_FORMAT_VERSION
    ));

    // 6b. Unsupported cipher algorithm ID in header.
    let mut wrong_alg = envelope.clone();
    wrong_alg[6] = ENVELOPE_ALG_AES_256_GCM.wrapping_add(1);
    assert!(matches!(
        decrypt_record(&key, "rec-alpha", &wrong_alg),
        Err(OwoError::InvalidEnvelope { .. })
    ));

    // 6c. Unsupported key ID in header.
    let mut wrong_key_id = envelope.clone();
    wrong_key_id[7] = ENVELOPE_KEY_ID_DEFAULT.wrapping_add(1);
    assert!(matches!(
        decrypt_record(&key, "rec-alpha", &wrong_key_id),
        Err(OwoError::InvalidEnvelope { .. })
    ));

    // 6d. Legacy OWOT (ChaCha20-Poly1305) magic fails closed with a clear migration diagnostic.
    let mut legacy_owot = envelope.clone();
    legacy_owot[0..4].copy_from_slice(b"OWOT");
    assert!(matches!(
        decrypt_record(&key, "rec-alpha", &legacy_owot),
        Err(OwoError::InvalidEnvelope { reason }) if reason.contains("OWOT")
    ));

    // 7. Swapped record_id AAD (cross-record replay/swap attack).
    assert!(matches!(
        decrypt_record(&key, "rec-beta", &envelope),
        Err(OwoError::DecryptionFailed)
    ));

    // 8. Wrong key.
    let other_key = MasterKey::generate()?;
    assert!(matches!(
        decrypt_record(&other_key, "rec-alpha", &envelope),
        Err(OwoError::DecryptionFailed)
    ));
    Ok(())
}

#[test]
fn in_memory_key_provider_lifecycle_and_master_key_validation()
-> Result<(), Box<dyn std::error::Error>> {
    assert!(matches!(
        MasterKey::from_slice(&[0_u8; MASTER_KEY_LEN - 1]),
        Err(OwoError::InvalidKeyLength {
            actual: 31,
            expected: 32,
        })
    ));

    let provider = InMemoryKeyProvider::new();
    assert!(provider.load_key()?.is_none());

    let created = provider.get_or_create_key()?;
    let second = provider.get_or_create_key()?;
    assert_eq!(created.expose_bytes(), second.expose_bytes());

    let loaded = provider.load_key()?.ok_or("expected key after creation")?;
    assert_eq!(loaded.expose_bytes(), created.expose_bytes());

    provider.delete_key()?;
    assert!(provider.load_key()?.is_none());

    // Idempotent delete when already empty.
    provider.delete_key()?;
    Ok(())
}

#[test]
fn keychain_key_provider_validates_identifiers_and_fails_closed_when_unentitled()
-> Result<(), Box<dyn std::error::Error>> {
    assert!(matches!(
        KeychainKeyProvider::new("", "account"),
        Err(OwoError::InvalidDomainValue {
            field: "service",
            ..
        })
    ));
    assert!(matches!(
        KeychainKeyProvider::new(" padded ", "account"),
        Err(OwoError::InvalidDomainValue {
            field: "service",
            ..
        })
    ));
    assert!(matches!(
        KeychainKeyProvider::new("service", "bad\0account"),
        Err(OwoError::InvalidDomainValue {
            field: "account",
            ..
        })
    ));

    let default_kc = KeychainKeyProvider::default_speak();
    assert_eq!(default_kc.service(), "dev.constdecimalserrno.owo-speak");
    assert_eq!(default_kc.account(), "transcript-master-key-v1");

    let feedback_kc = KeychainKeyProvider::default_feedback();
    assert_eq!(feedback_kc.service(), "dev.constdecimalserrno.owo-speak");
    assert_eq!(feedback_kc.account(), "feedback-master-key-v1");
    assert_ne!(default_kc.account(), feedback_kc.account());

    // In unsigned CI/test binaries, macOS Data Protection Keychain rejects access with
    // errSecMissingEntitlement (-34018), mapped to KeyProviderUnavailable.
    // On signed/entitled builds, load_key returns Ok(None) cleanly for a fresh account.
    let probe = KeychainKeyProvider::new(
        "dev.constdecimalserrno.owo-speak.ci-probe",
        "nonexistent-probe-account",
    )?;
    match probe.load_key() {
        Ok(None) => {}
        Err(OwoError::KeyProviderUnavailable { .. }) => {}
        other => {
            return Err(format!("unexpected keychain probe outcome: {:?}", other.is_ok()).into());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires signed macOS binary with Data Protection Keychain entitlement"]
fn keychain_key_provider_signed_roundtrip_smoke() -> Result<(), Box<dyn std::error::Error>> {
    let provider = KeychainKeyProvider::new(
        "dev.constdecimalserrno.owo-speak.smoke",
        format!("smoke-key-{}", std::process::id()),
    )?;
    let created = provider.get_or_create_key()?;
    let loaded = provider
        .load_key()?
        .ok_or("expected key from Data Protection Keychain")?;
    assert_eq!(created.expose_bytes(), loaded.expose_bytes());
    provider.delete_key()?;
    assert!(provider.load_key()?.is_none());
    Ok(())
}
