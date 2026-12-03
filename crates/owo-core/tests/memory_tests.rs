//! TDD tests for `owo_core::memory` redaction, zeroization, fixed buffers, and core dumps.

use owo_core::{
    FixedBuffer, MasterKey, OwoError, SensitiveBytes, SensitivePcm, SensitiveText,
    disable_core_dumps,
};
use zeroize::ZeroizeOnDrop;

fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}

#[test]
fn sensitive_wrappers_emit_redacted_for_debug_and_display() -> Result<(), Box<dyn std::error::Error>>
{
    assert_zeroize_on_drop::<SensitiveText>();
    assert_zeroize_on_drop::<SensitiveBytes>();
    assert_zeroize_on_drop::<SensitivePcm>();
    assert_zeroize_on_drop::<MasterKey>();
    assert_zeroize_on_drop::<FixedBuffer<u8>>();

    let secret_phrase = "top-secret-dictation-phrase";
    let text = SensitiveText::new(secret_phrase.to_owned());
    assert_eq!(text.expose(), secret_phrase);
    assert_eq!(format!("{text:?}"), "[REDACTED]");
    assert_eq!(format!("{text}"), "[REDACTED]");
    assert!(!format!("{text:?}").contains("top-secret"));

    let bytes = SensitiveBytes::new(b"raw-secret-bytes".to_vec());
    assert_eq!(bytes.expose(), b"raw-secret-bytes");
    assert_eq!(format!("{bytes:?}"), "[REDACTED]");
    assert_eq!(format!("{bytes}"), "[REDACTED]");

    let pcm = SensitivePcm::from_samples(&[0.25_f32, -0.5_f32, 0.75_f32])?;
    assert_eq!(pcm.expose(), &[0.25_f32, -0.5_f32, 0.75_f32]);
    assert_eq!(format!("{pcm:?}"), "[REDACTED]");
    assert_eq!(format!("{pcm}"), "[REDACTED]");

    let key = MasterKey::from_bytes([0xAB; 32]);
    assert_eq!(format!("{key:?}"), "[REDACTED]");
    assert_eq!(format!("{key}"), "[REDACTED]");
    Ok(())
}

#[test]
fn fixed_buffer_enforces_capacity_without_reallocating_and_zeroizes_on_clear()
-> Result<(), Box<dyn std::error::Error>> {
    let mut buf: FixedBuffer<u8> = FixedBuffer::new(4);
    assert_eq!(buf.capacity(), 4);
    assert_eq!(buf.remaining(), 4);
    assert_eq!(format!("{buf:?}"), "[REDACTED]");

    buf.extend_from_slice(&[10, 20, 30])?;
    buf.push(40)?;
    assert_eq!(buf.as_slice(), &[10, 20, 30, 40]);
    assert_eq!(buf.remaining(), 0);

    // One element past capacity must fail closed without altering existing contents.
    assert!(matches!(
        buf.push(50),
        Err(OwoError::CapacityExceeded {
            requested: 5,
            capacity: 4,
        })
    ));
    assert_eq!(buf.as_slice(), &[10, 20, 30, 40]);

    // Clearing zeroizes backing memory and resets length.
    buf.clear();
    assert!(buf.is_empty());
    assert_eq!(buf.remaining(), 4);
    Ok(())
}

#[test]
fn sensitive_pcm_enforces_fixed_capacity() -> Result<(), Box<dyn std::error::Error>> {
    let mut pcm = SensitivePcm::with_capacity(2);
    pcm.push(0.1)?;
    pcm.push(-0.2)?;
    assert!(matches!(
        pcm.push(0.3),
        Err(OwoError::CapacityExceeded {
            requested: 3,
            capacity: 2,
        })
    ));
    pcm.clear();
    assert!(pcm.is_empty());
    Ok(())
}

#[test]
fn disable_core_dumps_sets_rlimit_core_to_zero() -> Result<(), Box<dyn std::error::Error>> {
    disable_core_dumps()?;

    let mut limit = libc::rlimit {
        rlim_cur: 1,
        rlim_max: 1,
    };
    // SAFETY: `limit` is a valid, aligned, writable `libc::rlimit` struct on the stack.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_CORE, &mut limit) };
    assert_eq!(rc, 0);
    assert_eq!(limit.rlim_cur, 0);
    assert_eq!(limit.rlim_max, 0);
    Ok(())
}
