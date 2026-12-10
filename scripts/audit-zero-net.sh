#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_BUNDLE="${1:-$ROOT_DIR/target/bundle/OwO Speak.app}"
XPC_BUNDLE="$APP_BUNDLE/Contents/XPCServices/dev.constdecimalserrno.owo-speak.core.xpc"
CAM_EXT_BUNDLE="$APP_BUNDLE/Contents/Library/SystemExtensions/dev.constdecimalserrno.owo-speak.camera-extension.systemextension"
UI_BIN="$APP_BUNDLE/Contents/MacOS/owo-ui"
CLI_BIN="$APP_BUNDLE/Contents/MacOS/owo-speak"
XPC_BIN="$XPC_BUNDLE/Contents/MacOS/owo-core-xpc"
CAM_EXT_BIN="$CAM_EXT_BUNDLE/Contents/MacOS/OwOCameraExtension"

fail() {
  echo "AUDIT FAILURE: $1" >&2
  exit 1
}

if [ ! -d "$APP_BUNDLE" ]; then
  fail "App bundle not found at: $APP_BUNDLE"
fi
if [ ! -x "$UI_BIN" ]; then
  fail "owo-ui binary not found at: $UI_BIN"
fi
if [ ! -x "$CLI_BIN" ]; then
  fail "owo-speak binary not found at: $CLI_BIN"
fi
if [ ! -x "$XPC_BIN" ]; then
  fail "owo-core-xpc binary not found at: $XPC_BIN"
fi
if [ ! -x "$CAM_EXT_BIN" ]; then
  fail "OwOCameraExtension binary not found at: $CAM_EXT_BIN"
fi
if [ ! -f "$CAM_EXT_BUNDLE/Contents/Info.plist" ]; then
  fail "owo-camera-extension Info.plist not found at: $CAM_EXT_BUNDLE/Contents/Info.plist"
fi
plutil -lint "$CAM_EXT_BUNDLE/Contents/Info.plist" >/dev/null
APP_VER="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP_BUNDLE/Contents/Info.plist")"
CAM_EXT_VER="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$CAM_EXT_BUNDLE/Contents/Info.plist")"
if [ "$CAM_EXT_VER" != "$APP_VER" ]; then
  fail "owo-camera-extension version ($CAM_EXT_VER) does not match OwO Speak.app ($APP_VER)"
fi

echo "==> [1/6] Verifying single-architecture Apple Silicon (arm64) binaries"
for bin in "$UI_BIN" "$CLI_BIN" "$XPC_BIN" "$CAM_EXT_BIN"; do
  archs="$(lipo -archs "$bin")"
  if [ "$archs" != "arm64" ]; then
    fail "Expected single-arch arm64 for $bin, got: $archs"
  fi
done

echo "==> [2/6] Verifying codesign signatures, Hardened Runtime, App Sandbox, and zero network entitlements"
codesign --verify --deep --strict "$APP_BUNDLE"
codesign --verify --strict "$CAM_EXT_BUNDLE"

plist_bool_true() {
  local ent_xml="$1"
  local key="$2"
  printf '%s\n' "$ent_xml" | python3 -c 'import plistlib, sys; d = plistlib.loads(sys.stdin.buffer.read()); sys.exit(0 if d.get(sys.argv[1]) is True else 1)' "$key" 2>/dev/null
}

audit_entitlements() {
  local target_path="$1"
  local require_sandbox="$2"
  local label="$3"

  local cs_info
  cs_info="$(codesign -dv "$target_path" 2>&1)"
  if ! printf '%s\n' "$cs_info" | grep -q "flags=.*runtime"; then
    fail "$label is missing Hardened Runtime flag"
  fi

  local ent_xml
  ent_xml="$(codesign -dv --entitlements - --xml "$target_path" 2>/dev/null || true)"
  if [ -z "$ent_xml" ]; then
    fail "$label has empty entitlements"
  fi

  if [ "$require_sandbox" = "yes" ]; then
    if ! plist_bool_true "$ent_xml" "com.apple.security.app-sandbox"; then
      fail "$label MUST have com.apple.security.app-sandbox = true"
    fi
  fi

  local forbidden
  for forbidden in \
    "com.apple.security.network.client" \
    "com.apple.security.network.server" \
    "com.apple.security.get-task-allow" \
    "com.apple.security.cs.disable-library-validation" \
    "com.apple.security.cs.allow-dyld-environment-variables" \
    "com.apple.security.cs.allow-unsigned-executable-memory"; do
    if printf '%s\n' "$ent_xml" | grep -q "$forbidden"; then
      fail "$label contains forbidden entitlement: $forbidden"
    fi
  done
}

audit_entitlements "$XPC_BUNDLE" "yes" "owo-core.xpc"
audit_entitlements "$CAM_EXT_BUNDLE" "yes" "owo-camera-extension.systemextension"
CAM_EXT_ENT="$(codesign -dv --entitlements - --xml "$CAM_EXT_BUNDLE" 2>/dev/null || true)"
if ! plist_bool_true "$CAM_EXT_ENT" "com.apple.security.device.camera"; then
  fail "owo-camera-extension.systemextension MUST have com.apple.security.device.camera = true"
fi
audit_entitlements "$CLI_BIN" "no" "owo-speak"
audit_entitlements "$APP_BUNDLE" "no" "OwO Speak.app (owo-ui)"

echo "==> [3/6] Verifying otool -L has ZERO dynamic linkage to networking libraries"
BANNED_LIBS_REGEX='(CFNetwork|Network\.framework|libcurl|libssl|libcrypto|WebKit)'
for bin in "$UI_BIN" "$CLI_BIN" "$XPC_BIN" "$CAM_EXT_BIN"; do
  linked="$(otool -L "$bin")"
  if printf '%s\n' "$linked" | grep -E "$BANNED_LIBS_REGEX"; then
    fail "Banned network library linked in $bin"
  fi
done

echo "==> [4/6] Verifying nm -u has ZERO imported network/socket symbols"
STRICT_SYMS_REGEX='(^|[[:space:]])(_socket$|_connect$|_sendto$|_recvfrom$|_getaddrinfo$|_CFStream|_NSURLSession|_nw_connection)'
for bin in "$UI_BIN" "$XPC_BIN" "$CAM_EXT_BIN"; do
  syms="$(nm -u "$bin")"
  if printf '%s\n' "$syms" | grep -E "$STRICT_SYMS_REGEX"; then
    fail "Banned network/socket symbol imported in $bin"
  fi
done

echo "==> [5/6] Verifying code-signed Contents/Resources/owo-component.json drop-in manifest"
"$ROOT_DIR/scripts/validate-component-manifest.sh" --bundle "$APP_BUNDLE"

echo "==> [6/6] Verifying cargo-deny zero-network crate bans across workspace"
if command -v cargo-deny >/dev/null 2>&1 && [ -f "$ROOT_DIR/deny.toml" ]; then
  (cd "$ROOT_DIR" && cargo deny check bans)
else
  echo "    (cargo-deny not installed in PATH; skipped local ban check)"
fi

echo "==> ZERO-NETWORK AUDIT PASSED for owo-ui, owo-speak, owo-core.xpc, and owo-camera-extension.systemextension"
