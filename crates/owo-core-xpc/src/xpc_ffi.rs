//! Safe Rust wrappers over `c/xpc_bridge.c` (`libxpc` C API) enforcing peer code-signing /
//! team-identity verification strictly BEFORE `xpc_connection_activate`, and zero-copy
//! `xpc_shmem_create` / `xpc_shmem_map` handoff.

use std::ffi::{CString, c_char, c_int, c_void};
use std::ptr::NonNull;

use zeroize::Zeroizing;

use crate::error::{XpcCoreError, XpcCoreResult};
use crate::protocol::MAX_XPC_PCM_BYTES;

/// Canonical XPC service bundle identifier embedded inside `OwO Speak.app/Contents/XPCServices/`.
pub const OWO_CORE_XPC_SERVICE_ID: &str = "dev.constdecimalserrno.owo-speak.core";

/// Canonical parent app bundle identifier authenticated as the sole XPC caller.
pub const OWO_UI_BUNDLE_ID: &str = "dev.constdecimalserrno.owo-speak";

/// XPC dictionary key carrying JSON-encoded bounded request/response payloads.
pub const XPC_KEY_PAYLOAD: &str = "owo_payload";

/// XPC dictionary key carrying the `xpc_shmem_t` handle for the 256 KiB dual-channel PCM ring.
pub const XPC_KEY_SHMEM: &str = "owo_shmem";

/// XPC dictionary key carrying the `TranscribeSegment` PCM sidecar (`f32` little-endian bytes).
pub const XPC_KEY_PCM: &str = "owo_pcm";

/// Opaque handle representing a macOS `xpc_object_t` / `xpc_connection_t`.
pub type RawXpcObject = *mut c_void;

/// C callback invoked by `owo_xpc_connection_set_event_handler_fn`.
pub type RawXpcEventCallback =
    unsafe extern "C" fn(peer: RawXpcObject, event: RawXpcObject, ctx: *mut c_void);

/// C callback invoked by `xpc_main` for every newly accepted peer connection.
pub type RawXpcPeerCallback = unsafe extern "C" fn(peer: RawXpcObject);

unsafe extern "C" {
    fn owo_xpc_connection_create_service(service_name: *const c_char) -> RawXpcObject;
    fn owo_xpc_connection_set_peer_team_identity(
        connection: RawXpcObject,
        signing_identifier: *const c_char,
    ) -> c_int;
    fn owo_xpc_connection_set_peer_code_signing(
        connection: RawXpcObject,
        requirement: *const c_char,
    ) -> c_int;
    fn owo_xpc_connection_set_event_handler_fn(
        connection: RawXpcObject,
        callback: RawXpcEventCallback,
        ctx: *mut c_void,
    );
    fn owo_xpc_connection_activate(connection: RawXpcObject);
    fn owo_xpc_connection_cancel(connection: RawXpcObject);
    fn owo_xpc_connection_send_message(connection: RawXpcObject, message: RawXpcObject);
    fn owo_xpc_connection_send_message_with_reply_sync(
        connection: RawXpcObject,
        message: RawXpcObject,
    ) -> RawXpcObject;
    fn owo_xpc_shmem_create(region: *mut c_void, length: usize) -> RawXpcObject;
    fn owo_xpc_shmem_map(xshmem: RawXpcObject, out_region: *mut *mut c_void) -> usize;
    fn owo_xpc_dict_create() -> RawXpcObject;
    fn owo_xpc_dict_create_reply(original: RawXpcObject) -> RawXpcObject;
    fn owo_xpc_dict_set_bytes(
        dict: RawXpcObject,
        key: *const c_char,
        bytes: *const u8,
        length: usize,
    );
    fn owo_xpc_dict_get_bytes(
        dict: RawXpcObject,
        key: *const c_char,
        out_length: *mut usize,
    ) -> *const u8;
    fn owo_xpc_dict_set_value(dict: RawXpcObject, key: *const c_char, value: RawXpcObject);
    fn owo_xpc_dict_get_value(dict: RawXpcObject, key: *const c_char) -> RawXpcObject;
    fn owo_xpc_is_dictionary(obj: RawXpcObject) -> bool;
    fn owo_xpc_is_error(obj: RawXpcObject) -> bool;
    fn owo_xpc_release(obj: RawXpcObject);
    fn owo_xpc_main_run(peer_handler: RawXpcPeerCallback) -> !;
}

/// Kernel-enforced peer authentication policy applied strictly BEFORE `xpc_connection_activate`
/// (authenticating via Mach audit token + code signing, never raw PID).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XpcPeerAuthPolicy {
    /// macOS 14.4+ `xpc_connection_set_peer_team_identity_requirement(conn, signing_identifier)`:
    /// requires the peer to carry the same Apple Developer Team ID as the local binary and match
    /// `signing_identifier` (when `Some`).
    TeamIdentity {
        /// Optional expected signing identifier (e.g., `dev.constdecimalserrno.owo-speak`).
        signing_identifier: Option<String>,
    },
    /// macOS 12.0+ `xpc_connection_set_peer_code_signing_requirement(conn, requirement)`:
    /// requires the peer's Mach audit token to satisfy a macOS code-signing requirement string
    /// (e.g., `identifier "dev.constdecimalserrno.owo-speak"`).
    CodeSigningRequirement {
        /// Validated macOS Security framework requirement expression.
        requirement: String,
    },
}

impl XpcPeerAuthPolicy {
    /// Default production policy pinning callers to the identically signed `OwO Speak.app`
    /// bundle within the same Apple Team ID.
    #[must_use]
    pub fn default_team_pinned() -> Self {
        Self::TeamIdentity {
            signing_identifier: Some(OWO_UI_BUNDLE_ID.to_owned()),
        }
    }

    /// Ad-hoc / local-CI fallback policy pinning strictly to the bundle identifier via
    /// `xpc_connection_set_peer_code_signing_requirement`.
    #[must_use]
    pub fn bundle_identifier_pinned(bundle_id: &str) -> Self {
        Self::CodeSigningRequirement {
            requirement: format!("identifier \"{bundle_id}\""),
        }
    }

    /// Validates that the policy contains non-empty, NUL-free, bounded parameters.
    pub fn validate(&self) -> XpcCoreResult<()> {
        match self {
            Self::TeamIdentity { signing_identifier } => {
                if let Some(id) = signing_identifier
                    && (id.is_empty() || id.len() > 256 || id.contains('\0'))
                {
                    return Err(XpcCoreError::InvalidArgument {
                        field: "signing_identifier",
                        reason: "must be 1..=256 bytes without NUL".to_owned(),
                    });
                }
                Ok(())
            }
            Self::CodeSigningRequirement { requirement } => {
                if requirement.is_empty() || requirement.len() > 1024 || requirement.contains('\0')
                {
                    return Err(XpcCoreError::InvalidArgument {
                        field: "requirement",
                        reason: "must be 1..=1024 bytes without NUL".to_owned(),
                    });
                }
                Ok(())
            }
        }
    }

    /// Applies this kernel-verified peer requirement to an inactive `xpc_connection_t`.
    ///
    /// # Safety
    /// `connection` must be a valid non-null, not-yet-activated `xpc_connection_t`.
    pub unsafe fn apply_before_activate(&self, connection: RawXpcObject) -> XpcCoreResult<()> {
        self.validate()?;
        if connection.is_null() {
            return Err(XpcCoreError::Transport {
                operation: "apply_peer_auth",
                detail: "null xpc_connection_t".to_owned(),
            });
        }
        let status = match self {
            Self::TeamIdentity { signing_identifier } => match signing_identifier {
                Some(id) => {
                    let c_id =
                        CString::new(id.as_str()).map_err(|_| XpcCoreError::InvalidArgument {
                            field: "signing_identifier",
                            reason: "interior NUL byte".to_owned(),
                        })?;
                    // SAFETY: `connection` is a valid inactive `xpc_connection_t` and `c_id` is NUL-terminated.
                    unsafe { owo_xpc_connection_set_peer_team_identity(connection, c_id.as_ptr()) }
                }
                None => {
                    // SAFETY: `connection` is a valid inactive `xpc_connection_t`; NULL signing_identifier
                    // checks Team ID match alone per `xpc/connection.h:910`.
                    unsafe {
                        owo_xpc_connection_set_peer_team_identity(connection, std::ptr::null())
                    }
                }
            },
            Self::CodeSigningRequirement { requirement } => {
                let c_req = CString::new(requirement.as_str()).map_err(|_| {
                    XpcCoreError::InvalidArgument {
                        field: "requirement",
                        reason: "interior NUL byte".to_owned(),
                    }
                })?;
                // SAFETY: `connection` is a valid inactive `xpc_connection_t` and `c_req` is NUL-terminated.
                unsafe { owo_xpc_connection_set_peer_code_signing(connection, c_req.as_ptr()) }
            }
        };
        if status != 0 {
            return Err(XpcCoreError::Transport {
                operation: "xpc_connection_set_peer_requirement",
                detail: format!("kernel rejected peer requirement (errno={status})"),
            });
        }
        Ok(())
    }
}

/// Owned RAII handle wrapping a macOS `xpc_shmem_t` object.
pub struct XpcShmemHandle {
    /// The owned `xpc_shmem_t`; released on drop.
    raw: NonNull<c_void>,
}

// SAFETY: `xpc_object_t` values are thread-safe reference-counted objects in `libxpc`.
unsafe impl Send for XpcShmemHandle {}

impl XpcShmemHandle {
    /// Boxes a page-aligned `mmap(MAP_SHARED | MAP_ANON)` region into an `xpc_shmem_t`.
    ///
    /// # Safety
    /// `region` must point to a valid page-aligned `mmap(MAP_SHARED | MAP_ANON)` allocation of
    /// at least `length` bytes (never `malloc()`).
    pub unsafe fn create_from_mmap(region: *mut c_void, length: usize) -> XpcCoreResult<Self> {
        if region.is_null() || length == 0 {
            return Err(XpcCoreError::SharedMemory {
                operation: "xpc_shmem_create",
                detail: "region must be non-null and length non-zero".to_owned(),
            });
        }
        // SAFETY: Caller guaranteed `region` is a valid `mmap(MAP_SHARED | MAP_ANON)` mapping.
        let raw = unsafe { owo_xpc_shmem_create(region, length) };
        let non_null = NonNull::new(raw).ok_or_else(|| XpcCoreError::SharedMemory {
            operation: "xpc_shmem_create",
            detail: "xpc_shmem_create returned null".to_owned(),
        })?;
        Ok(Self { raw: non_null })
    }

    /// Maps this `xpc_shmem_t` into the calling process's address space via `xpc_shmem_map`.
    /// The caller owns the returned `(ptr, len)` mapping and must `munmap` it.
    pub fn map_into_current_process(&self) -> XpcCoreResult<(NonNull<u8>, usize)> {
        let mut out_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `self.raw` is a valid `xpc_shmem_t` and `&mut out_ptr` is a writable stack slot.
        let mapped_len = unsafe { owo_xpc_shmem_map(self.raw.as_ptr(), &raw mut out_ptr) };
        if mapped_len == 0 || out_ptr.is_null() {
            return Err(XpcCoreError::SharedMemory {
                operation: "xpc_shmem_map",
                detail: "xpc_shmem_map returned 0 bytes or null pointer".to_owned(),
            });
        }
        let non_null =
            NonNull::new(out_ptr.cast::<u8>()).ok_or_else(|| XpcCoreError::SharedMemory {
                operation: "xpc_shmem_map",
                detail: "xpc_shmem_map returned null pointer".to_owned(),
            })?;
        Ok((non_null, mapped_len))
    }

    /// Returns the raw `xpc_object_t` pointer for attachment to an XPC dictionary.
    #[must_use]
    pub fn as_raw(&self) -> RawXpcObject {
        self.raw.as_ptr()
    }
}

impl Drop for XpcShmemHandle {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is an owned `xpc_object_t` created by `xpc_shmem_create`.
        unsafe {
            owo_xpc_release(self.raw.as_ptr());
        }
    }
}

/// Owned RAII client connection to the App-Sandboxed `dev.constdecimalserrno.owo-speak.core`
/// XPC service, enforcing peer authentication before activation.
pub struct XpcClientConnection {
    /// The owned, activated `xpc_connection_t`; released on drop.
    conn: NonNull<c_void>,
}

// SAFETY: `xpc_connection_t` is thread-safe per `libxpc` documentation.
unsafe impl Send for XpcClientConnection {}

impl XpcClientConnection {
    /// Creates, authenticates, and activates a connection to `service_name`.
    pub fn connect(service_name: &str, peer_policy: &XpcPeerAuthPolicy) -> XpcCoreResult<Self> {
        if service_name.is_empty() || service_name.len() > 256 || service_name.contains('\0') {
            return Err(XpcCoreError::InvalidArgument {
                field: "service_name",
                reason: "must be 1..=256 bytes without NUL".to_owned(),
            });
        }
        peer_policy.validate()?;

        let c_name = CString::new(service_name).map_err(|_| XpcCoreError::InvalidArgument {
            field: "service_name",
            reason: "interior NUL byte".to_owned(),
        })?;

        // SAFETY: `c_name` is a valid NUL-terminated service name string.
        let raw_conn = unsafe { owo_xpc_connection_create_service(c_name.as_ptr()) };
        let conn = NonNull::new(raw_conn).ok_or_else(|| XpcCoreError::Transport {
            operation: "xpc_connection_create",
            detail: format!("failed to create XPC connection to `{service_name}`"),
        })?;

        // Apply kernel peer verification STRICTLY before `xpc_connection_activate`.
        // SAFETY: `conn` is newly created and inactive.
        if let Err(err) = unsafe { peer_policy.apply_before_activate(conn.as_ptr()) } {
            // SAFETY: Clean up inactive connection on auth setup failure.
            unsafe {
                owo_xpc_connection_cancel(conn.as_ptr());
                owo_xpc_release(conn.as_ptr());
            }
            return Err(err);
        }

        // SAFETY: `noop_client_event_handler` is a valid `extern "C"` callback and `conn` is valid.
        unsafe {
            owo_xpc_connection_set_event_handler_fn(
                conn.as_ptr(),
                noop_client_event_handler,
                std::ptr::null_mut(),
            );
            owo_xpc_connection_activate(conn.as_ptr());
        }

        Ok(Self { conn })
    }

    /// Sends a bounded byte payload (plus an optional `xpc_shmem_t` handle and `owo_pcm` sidecar)
    /// synchronously and returns the raw reply payload bytes.
    pub fn send_request_sync(
        &self,
        payload_bytes: &[u8],
        shmem: Option<&XpcShmemHandle>,
        pcm: Option<&[u8]>,
        max_reply_bytes: usize,
    ) -> XpcCoreResult<Zeroizing<Vec<u8>>> {
        if let Some(pcm) = pcm
            && pcm.len() > MAX_XPC_PCM_BYTES
        {
            return Err(XpcCoreError::FrameTooLarge {
                actual: pcm.len(),
                max: MAX_XPC_PCM_BYTES,
            });
        }
        let key_pcm = CString::new(XPC_KEY_PCM).map_err(|_| XpcCoreError::Codec {
            context: "xpc pcm key",
            message: "invalid C key".to_owned(),
        })?;
        let key_payload = CString::new(XPC_KEY_PAYLOAD).map_err(|_| XpcCoreError::Codec {
            context: "xpc payload key",
            message: "invalid C key".to_owned(),
        })?;
        // SAFETY: `owo_xpc_dict_create` allocates a fresh owned `xpc_dictionary_t`.
        let msg = unsafe { owo_xpc_dict_create() };
        if msg.is_null() {
            return Err(XpcCoreError::Transport {
                operation: "xpc_dictionary_create",
                detail: "allocated null dictionary".to_owned(),
            });
        }

        // SAFETY: `msg` and `key_payload` are valid; `payload_bytes` is readable for its length.
        unsafe {
            owo_xpc_dict_set_bytes(
                msg,
                key_payload.as_ptr(),
                payload_bytes.as_ptr(),
                payload_bytes.len(),
            );
        }

        if let Some(pcm) = pcm {
            // SAFETY: `msg` and `key_pcm` are valid; `pcm` is readable for its length.
            unsafe {
                owo_xpc_dict_set_bytes(msg, key_pcm.as_ptr(), pcm.as_ptr(), pcm.len());
            }
        }

        if let Some(shmem_handle) = shmem {
            let key_shmem = CString::new(XPC_KEY_SHMEM).map_err(|_| XpcCoreError::Codec {
                context: "xpc shmem key",
                message: "invalid C key".to_owned(),
            })?;
            // SAFETY: `msg` and `shmem_handle.as_raw()` are valid XPC objects.
            unsafe {
                owo_xpc_dict_set_value(msg, key_shmem.as_ptr(), shmem_handle.as_raw());
            }
        }

        // SAFETY: `self.conn` is activated and `msg` is a valid XPC dictionary.
        let reply =
            unsafe { owo_xpc_connection_send_message_with_reply_sync(self.conn.as_ptr(), msg) };
        // SAFETY: Release caller's reference to `msg` after send completes.
        unsafe {
            owo_xpc_release(msg);
        }

        if reply.is_null() {
            return Err(XpcCoreError::Transport {
                operation: "xpc_connection_send_message_with_reply_sync",
                detail: "received null reply object".to_owned(),
            });
        }

        // SAFETY: `reply` is an owned non-null `xpc_object_t` released unconditionally below.
        let result = unsafe {
            if owo_xpc_is_error(reply) || !owo_xpc_is_dictionary(reply) {
                Err(XpcCoreError::Transport {
                    operation: "xpc_reply",
                    detail: "peer returned XPC error or non-dictionary reply".to_owned(),
                })
            } else {
                let mut out_len: usize = 0;
                let data_ptr =
                    owo_xpc_dict_get_bytes(reply, key_payload.as_ptr(), &raw mut out_len);
                if data_ptr.is_null() || out_len == 0 {
                    Err(XpcCoreError::Transport {
                        operation: "xpc_reply",
                        detail: "reply dictionary missing payload bytes".to_owned(),
                    })
                } else if out_len > max_reply_bytes {
                    Err(XpcCoreError::FrameTooLarge {
                        actual: out_len,
                        max: max_reply_bytes,
                    })
                } else {
                    Ok(Zeroizing::new(
                        std::slice::from_raw_parts(data_ptr, out_len).to_vec(),
                    ))
                }
            }
        };

        // SAFETY: Release owned `reply` object unconditionally.
        unsafe {
            owo_xpc_release(reply);
        }
        result
    }
}

impl Drop for XpcClientConnection {
    fn drop(&mut self) {
        // SAFETY: `self.conn` is an owned `xpc_connection_t`.
        unsafe {
            owo_xpc_connection_cancel(self.conn.as_ptr());
            owo_xpc_release(self.conn.as_ptr());
        }
    }
}

/// Helper used by `owo-core-xpc`'s `xpc_main` peer handler to validate, wire, and activate an
/// incoming XPC peer connection with mandatory code-signing/team authentication BEFORE activation.
///
/// # Safety
/// `peer` must be a freshly delivered inactive `xpc_connection_t` from `xpc_main`, and `handler`
/// must remain valid for the lifetime of the service.
pub unsafe fn accept_authenticated_peer(
    peer: RawXpcObject,
    policy: &XpcPeerAuthPolicy,
    handler: RawXpcEventCallback,
    ctx: *mut c_void,
) {
    if peer.is_null() {
        return;
    }
    // SAFETY: `peer` is inactive; if policy fails, fail closed by cancelling immediately.
    let auth_res = unsafe { policy.apply_before_activate(peer) };
    if auth_res.is_err() {
        // SAFETY: Fail-closed cancel on authentication setup failure.
        unsafe {
            owo_xpc_connection_cancel(peer);
        }
        return;
    }
    // SAFETY: `peer` is authenticated; attach handler before activating.
    unsafe {
        owo_xpc_connection_set_event_handler_fn(peer, handler, ctx);
        owo_xpc_connection_activate(peer);
    }
}

/// Mapped `(base_ptr, byte_len)` shared-memory view obtained via `xpc_shmem_map`.
pub type MappedShmemRegion = (NonNull<u8>, usize);

/// Extracted XPC request bytes (zeroized on drop) paired with an optional mapped `xpc_shmem` region and an optional
/// `owo_pcm` sidecar copy (zeroized on drop).
pub type ExtractedEventPayload = (
    Zeroizing<Vec<u8>>,
    Option<MappedShmemRegion>,
    Option<Zeroizing<Vec<u8>>>,
);

/// Extracts bounded request bytes (plus an optional mapped `xpc_shmem_t` pointer/len and an
/// optional `owo_pcm` sidecar of at most `MAX_XPC_PCM_BYTES`) from a live incoming XPC
/// dictionary event.
///
/// # Safety
/// `event` must be a valid `xpc_object_t` delivered to an XPC connection event handler.
pub unsafe fn extract_event_payload(
    event: RawXpcObject,
    max_bytes: usize,
) -> Option<XpcCoreResult<ExtractedEventPayload>> {
    // SAFETY: `owo_xpc_is_dictionary` safely checks `xpc_get_type(event)`.
    if unsafe { !owo_xpc_is_dictionary(event) } {
        return None;
    }
    let key_payload = match CString::new(XPC_KEY_PAYLOAD) {
        Ok(k) => k,
        Err(_) => return None,
    };
    let mut len: usize = 0;
    // SAFETY: `event` is a verified `xpc_dictionary_t` and `key_payload` is NUL-terminated.
    let data_ptr = unsafe { owo_xpc_dict_get_bytes(event, key_payload.as_ptr(), &raw mut len) };
    if data_ptr.is_null() || len == 0 {
        return Some(Err(XpcCoreError::Transport {
            operation: "extract_event_payload",
            detail: "missing request payload".to_owned(),
        }));
    }
    if len > max_bytes {
        return Some(Err(XpcCoreError::FrameTooLarge {
            actual: len,
            max: max_bytes,
        }));
    }
    // SAFETY: `data_ptr` is valid for `len` bytes for the duration of this event handler call.
    let bytes = Zeroizing::new(unsafe { std::slice::from_raw_parts(data_ptr, len).to_vec() });

    let Ok(key_pcm) = CString::new(XPC_KEY_PCM) else {
        return None;
    };
    let mut pcm_len: usize = 0;
    // SAFETY: `event` is a verified `xpc_dictionary_t` and `key_pcm` is NUL-terminated.
    let pcm_ptr = unsafe { owo_xpc_dict_get_bytes(event, key_pcm.as_ptr(), &raw mut pcm_len) };
    if pcm_len > MAX_XPC_PCM_BYTES {
        return Some(Err(XpcCoreError::FrameTooLarge {
            actual: pcm_len,
            max: MAX_XPC_PCM_BYTES,
        }));
    }
    let pcm = (!pcm_ptr.is_null()).then(|| {
        // SAFETY: `pcm_ptr` is valid for `pcm_len` bytes for the duration of this handler call.
        Zeroizing::new(unsafe { std::slice::from_raw_parts(pcm_ptr, pcm_len) }.to_vec())
    });

    let mapped_shmem = CString::new(XPC_KEY_SHMEM).ok().and_then(|key_shmem| {
        // SAFETY: `event` is a valid `xpc_dictionary_t`.
        let shmem_obj = unsafe { owo_xpc_dict_get_value(event, key_shmem.as_ptr()) };
        if shmem_obj.is_null() {
            return None;
        }
        let mut out_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `shmem_obj` is borrowed from `event`; `xpc_shmem_map` maps a fresh VM region.
        let mapped_len = unsafe { owo_xpc_shmem_map(shmem_obj, &raw mut out_ptr) };
        if mapped_len == 0 || out_ptr.is_null() {
            return None;
        }
        NonNull::new(out_ptr.cast::<u8>()).map(|nn| (nn, mapped_len))
    });

    Some(Ok((bytes, mapped_shmem, pcm)))
}

/// Sends a reply dictionary carrying `reply_bytes` back to `peer` for `original_event`.
///
/// # Safety
/// `peer` and `original_event` must be valid live XPC objects inside the event handler.
pub unsafe fn send_reply_payload(
    peer: RawXpcObject,
    original_event: RawXpcObject,
    reply_bytes: &[u8],
) {
    let Ok(key_payload) = CString::new(XPC_KEY_PAYLOAD) else {
        return;
    };
    // SAFETY: `original_event` is a valid dictionary from the peer.
    let reply = unsafe { owo_xpc_dict_create_reply(original_event) };
    if reply.is_null() {
        return;
    }
    // SAFETY: `reply` is a valid freshly created reply dictionary.
    unsafe {
        owo_xpc_dict_set_bytes(
            reply,
            key_payload.as_ptr(),
            reply_bytes.as_ptr(),
            reply_bytes.len(),
        );
        owo_xpc_connection_send_message(peer, reply);
        owo_xpc_release(reply);
    }
}

/// Enters macOS `xpc_main(peer_handler)` (never returns).
///
/// # Safety
/// Must be invoked once from the main thread of an embedded `.xpc` service executable.
pub unsafe fn run_xpc_main(peer_handler: RawXpcPeerCallback) -> ! {
    // SAFETY: Delegates directly to `libxpc`'s `xpc_main`.
    unsafe { owo_xpc_main_run(peer_handler) }
}

/// Event handler for the client connection: replies are synchronous, so unsolicited events are
/// ignored.
unsafe extern "C" fn noop_client_event_handler(
    _peer: RawXpcObject,
    _event: RawXpcObject,
    _ctx: *mut c_void,
) {
}
