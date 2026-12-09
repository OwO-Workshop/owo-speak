//! In-memory hygiene wrappers, fixed-capacity buffers, and core-dump suppression.

use std::fmt;

use secrecy::{ExposeSecret, SecretBox};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::error::{OwoError, OwoResult};

/// Redaction sentinel emitted by `Debug` and `Display` on all sensitive wrappers.
const REDACTED: &str = "[REDACTED]";

/// Zeroizing sensitive UTF-8 text wrapper whose `Debug` and `Display` emit `[REDACTED]`.
///
/// Wraps `String` directly inside `SecretBox<String>` so ownership transfers without
/// shrinking/reallocating the heap buffer (preventing unzeroed ghost copies) and wipes
/// the full allocation capacity on drop.
pub struct SensitiveText {
    inner: SecretBox<String>,
}

impl SensitiveText {
    /// Wraps `text` in a zeroizing secret container without reallocating its backing buffer.
    pub fn new(text: String) -> Self {
        Self {
            inner: SecretBox::new(Box::new(text)),
        }
    }

    /// Exposes the underlying secret string slice to authorized callers.
    pub fn expose(&self) -> &str {
        self.inner.expose_secret().as_str()
    }

    /// Returns the UTF-8 byte length of the contained text.
    pub fn len(&self) -> usize {
        self.expose().len()
    }

    /// Returns `true` when the contained text is empty.
    pub fn is_empty(&self) -> bool {
        self.expose().is_empty()
    }
}

impl ZeroizeOnDrop for SensitiveText {}

impl fmt::Debug for SensitiveText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

impl fmt::Display for SensitiveText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

/// Zeroizing sensitive byte buffer whose `Debug` and `Display` emit `[REDACTED]`.
///
/// Wraps `Vec<u8>` directly inside `SecretBox<Vec<u8>>` so ownership transfers without
/// `shrink_to_fit` / `realloc` (critical for AEAD decrypt outputs whose capacity includes
/// the stripped 16-byte AES-256-GCM tag) and wipes the full allocation capacity on drop.
pub struct SensitiveBytes {
    inner: SecretBox<Vec<u8>>,
}

impl SensitiveBytes {
    /// Wraps `bytes` in a zeroizing secret container without reallocating its backing buffer.
    pub fn new(bytes: Vec<u8>) -> Self {
        Self {
            inner: SecretBox::new(Box::new(bytes)),
        }
    }

    /// Exposes the underlying secret byte slice to authorized callers.
    pub fn expose(&self) -> &[u8] {
        self.inner.expose_secret().as_slice()
    }

    /// Returns the length in bytes.
    pub fn len(&self) -> usize {
        self.expose().len()
    }

    /// Returns `true` when empty.
    pub fn is_empty(&self) -> bool {
        self.expose().is_empty()
    }
}

impl ZeroizeOnDrop for SensitiveBytes {}

impl fmt::Debug for SensitiveBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

impl fmt::Display for SensitiveBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

/// Zeroizing fixed-capacity PCM audio buffer whose `Debug` and `Display` emit `[REDACTED]`.
pub struct SensitivePcm {
    inner: FixedBuffer<f32>,
}

impl SensitivePcm {
    /// Allocates a zeroed fixed-capacity PCM buffer for `capacity` `f32` samples.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: FixedBuffer::new(capacity),
        }
    }

    /// Creates a fixed-capacity PCM buffer initialized from `samples`.
    pub fn from_samples(samples: &[f32]) -> Self {
        Self {
            inner: FixedBuffer::from_slice_exact(samples),
        }
    }

    /// Appends a single PCM sample without reallocating the backing buffer.
    pub fn push(&mut self, sample: f32) -> OwoResult<()> {
        self.inner.push(sample)
    }

    /// Appends a slice of PCM samples without reallocating the backing buffer.
    pub fn extend_from_slice(&mut self, samples: &[f32]) -> OwoResult<()> {
        self.inner.extend_from_slice(samples)
    }

    /// Exposes the active PCM samples.
    pub fn expose(&self) -> &[f32] {
        self.inner.as_slice()
    }

    /// Returns the fixed sample capacity.
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Returns the number of active samples currently stored.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when no samples are stored.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Zeroizes all stored samples and resets length to zero.
    pub fn clear(&mut self) {
        self.inner.clear();
    }
}

impl ZeroizeOnDrop for SensitivePcm {}

impl fmt::Debug for SensitivePcm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

impl fmt::Display for SensitivePcm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

/// Pre-allocated fixed-capacity buffer backed by `Zeroizing<Box<[T]>>` so writes
/// never reallocate and leave unzeroed heap ghost copies.
pub struct FixedBuffer<T: Zeroize + Default + Copy> {
    data: Zeroizing<Box<[T]>>,
    len: usize,
}

impl<T: Zeroize + Default + Copy> FixedBuffer<T> {
    /// Pre-allocates a zeroed buffer with fixed `capacity`.
    pub fn new(capacity: usize) -> Self {
        Self {
            data: Zeroizing::new(vec![T::default(); capacity].into_boxed_slice()),
            len: 0,
        }
    }

    /// Allocates an exact-sized zeroizing buffer initialized from `slice`.
    pub(crate) fn from_slice_exact(slice: &[T]) -> Self {
        Self {
            data: Zeroizing::new(slice.to_vec().into_boxed_slice()),
            len: slice.len(),
        }
    }

    /// Returns the immutable capacity of the buffer.
    pub fn capacity(&self) -> usize {
        self.data.len()
    }

    /// Returns the number of written elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no elements have been written.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns remaining free capacity.
    pub fn remaining(&self) -> usize {
        // saturating_sub - `self.len` is bounded by `self.capacity()`, so underflow is impossible.
        self.capacity().saturating_sub(self.len)
    }

    /// Pushes one element if capacity allows, failing closed with [`OwoError::CapacityExceeded`].
    pub fn push(&mut self, value: T) -> OwoResult<()> {
        let requested = self
            .len
            .checked_add(1)
            .ok_or(OwoError::ArithmeticOverflow {
                context: "fixed buffer push",
            })?;
        if requested > self.capacity() {
            return Err(OwoError::CapacityExceeded {
                requested,
                capacity: self.capacity(),
            });
        }
        self.data[self.len] = value;
        self.len = requested;
        Ok(())
    }

    /// Copies `slice` into the buffer without reallocating, failing closed if it exceeds capacity.
    pub fn extend_from_slice(&mut self, slice: &[T]) -> OwoResult<()> {
        let requested = self
            .len
            .checked_add(slice.len())
            .ok_or(OwoError::ArithmeticOverflow {
                context: "fixed buffer extend",
            })?;
        if requested > self.capacity() {
            return Err(OwoError::CapacityExceeded {
                requested,
                capacity: self.capacity(),
            });
        }
        self.data[self.len..requested].copy_from_slice(slice);
        self.len = requested;
        Ok(())
    }

    /// Returns the initialized slice of elements.
    pub fn as_slice(&self) -> &[T] {
        &self.data[..self.len]
    }

    /// Explicitly zeroizes all written elements and resets length to zero.
    pub fn clear(&mut self) {
        for slot in &mut self.data[..self.len] {
            slot.zeroize();
        }
        self.len = 0;
    }
}

impl<T: Zeroize + Default + Copy> ZeroizeOnDrop for FixedBuffer<T> {}

impl<T: Zeroize + Default + Copy> fmt::Debug for FixedBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

/// Disables OS core dumps (`setrlimit(RLIMIT_CORE, 0)`) so crashes never write
/// sensitive audio, transcripts, or key material to `/cores/`.
pub fn disable_core_dumps() -> OwoResult<()> {
    let limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid, initialized `libc::rlimit` on the stack; `setrlimit`
    // only reads `*const rlimit` during the syscall and does not retain the pointer.
    let rc = unsafe { libc::setrlimit(libc::RLIMIT_CORE, &limit) };
    if rc != 0 {
        return Err(OwoError::ProcessHardeningFailed {
            context: "setrlimit(RLIMIT_CORE, 0)",
            source: std::io::Error::last_os_error(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_bytes_and_text_transfer_ownership_without_reallocation() {
        let mut raw_vec = Vec::with_capacity(64);
        raw_vec.extend_from_slice(b"decrypted-transcript-payload");
        let original_ptr = raw_vec.as_ptr();
        let wrapped = SensitiveBytes::new(raw_vec);
        assert_eq!(wrapped.expose().as_ptr(), original_ptr);

        let mut raw_str = String::with_capacity(64);
        raw_str.push_str("decrypted-transcript-text");
        let original_str_ptr = raw_str.as_ptr();
        let wrapped_text = SensitiveText::new(raw_str);
        assert_eq!(wrapped_text.expose().as_ptr(), original_str_ptr);
    }

    #[test]
    fn fixed_buffer_clear_zeroizes_backing_storage_bytes() -> OwoResult<()> {
        let mut buf: FixedBuffer<u8> = FixedBuffer::new(8);
        buf.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF])?;
        assert_eq!(&buf.data[..4], &[0xDE, 0xAD, 0xBE, 0xEF]);
        buf.clear();
        assert_eq!(&buf.data[..], &[0_u8; 8]);
        Ok(())
    }

    #[test]
    fn zeroize_on_drop_runs_volatile_wipe_on_fixed_buffer_elements() -> OwoResult<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static ZEROIZE_CALLS: AtomicUsize = AtomicUsize::new(0);

        #[derive(Clone, Copy, Default)]
        struct Probe(u8);

        impl Zeroize for Probe {
            fn zeroize(&mut self) {
                self.0.zeroize();
                ZEROIZE_CALLS.fetch_add(1, Ordering::SeqCst);
            }
        }

        ZEROIZE_CALLS.store(0, Ordering::SeqCst);
        {
            let mut buf: FixedBuffer<Probe> = FixedBuffer::new(3);
            buf.extend_from_slice(&[Probe(1), Probe(2), Probe(3)])?;
        }
        assert!(ZEROIZE_CALLS.load(Ordering::SeqCst) >= 3);
        Ok(())
    }
}
