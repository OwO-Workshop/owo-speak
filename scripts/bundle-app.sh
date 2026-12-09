#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TARGET_TRIPLE="aarch64-apple-darwin"
OUT_ROOT="${OWO_BUNDLE_OUT_DIR:-$ROOT_DIR/target/bundle}"
APP_NAME="OwO Speak.app"
XPC_NAME="dev.constdecimalserrno.owo-speak.core.xpc"
SIGN_IDENTITY="${CODESIGN_IDENTITY:--}"
REQUIRE_DEVELOPER_ID="${OWO_REQUIRE_DEVELOPER_ID:-0}"
case "${GITHUB_REF:-}" in
  refs/tags/v*) REQUIRE_DEVELOPER_ID="1" ;;
esac
if [ "$REQUIRE_DEVELOPER_ID" = "1" ]; then
  case "$SIGN_IDENTITY" in
    "Developer ID Application:"*) ;;
    *)
      echo "ERROR: release signing requires CODESIGN_IDENTITY starting with 'Developer ID Application:' (got '$SIGN_IDENTITY')" >&2
      exit 1
      ;;
  esac
fi

CODESIGN_EXTRA_ARGS=()
if [ -n "${OWO_SPEAK_SIGNING_KEYCHAIN:-}" ]; then
  CODESIGN_EXTRA_ARGS+=(--keychain "$OWO_SPEAK_SIGNING_KEYCHAIN")
fi
if [ "$SIGN_IDENTITY" != "-" ]; then
  if [ "${OWO_CODESIGN_TIMESTAMP:-}" = "1" ]; then
    CODESIGN_EXTRA_ARGS+=(--timestamp)
  else
    case "$SIGN_IDENTITY" in
      "Developer ID"*) CODESIGN_EXTRA_ARGS+=(--timestamp) ;;
      *) CODESIGN_EXTRA_ARGS+=(--timestamp=none) ;;
    esac
  fi
fi

echo "==> Validating Info.plist and entitlement plists with plutil -lint"
plutil -lint \
  "$ROOT_DIR/bundle/OwO-Speak.Info.plist" \
  "$ROOT_DIR/bundle/owo-core-xpc.Info.plist" \
  "$ROOT_DIR/entitlements/owo-ui.entitlements" \
  "$ROOT_DIR/entitlements/owo-core-xpc.entitlements"

echo "==> Validating drop-in component manifest (bundle/owo-component.json)"
"$ROOT_DIR/scripts/validate-component-manifest.sh"

ICON_NAME="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIconFile' "$ROOT_DIR/bundle/OwO-Speak.Info.plist")"
ICON_SRC="$ROOT_DIR/bundle/$ICON_NAME.icns"
if [ ! -f "$ICON_SRC" ]; then
  echo "ERROR: CFBundleIconFile '$ICON_NAME' has no $ICON_SRC (run ./scripts/make-icon.sh)" >&2
  exit 1
fi

echo "==> Building Apple Silicon release binaries ($TARGET_TRIPLE)"
cargo build \
  --release \
  --locked \
  --target "$TARGET_TRIPLE" \
  -p owo-core-xpc --bin owo-core-xpc \
  -p owo-app --bin owo-ui --bin owo-speak

CARGO_OUT_DIR="${CARGO_TARGET_DIR:-}"
if [ -z "$CARGO_OUT_DIR" ]; then
  CARGO_OUT_DIR="$(cargo metadata --no-deps --format-version 1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
fi
BIN_DIR="$CARGO_OUT_DIR/$TARGET_TRIPLE/release"
for bin_name in owo-ui owo-core-xpc owo-speak; do
  if [ ! -x "$BIN_DIR/$bin_name" ]; then
    echo "ERROR: expected release binary missing: $BIN_DIR/$bin_name" >&2
    exit 1
  fi
done

mkdir -p "$OUT_ROOT"
chmod 0700 "$OUT_ROOT"
STAGING_DIR="$(mktemp -d "$OUT_ROOT/.staging-XXXXXX")"
cleanup() {
  rm -rf "$STAGING_DIR"
}
trap cleanup EXIT

STAGED_APP="$STAGING_DIR/$APP_NAME"
STAGED_XPC="$STAGED_APP/Contents/XPCServices/$XPC_NAME"

mkdir -p \
  "$STAGED_APP/Contents/MacOS" \
  "$STAGED_XPC/Contents/MacOS" \
  "$STAGED_APP/Contents/Resources"

cp "$ROOT_DIR/bundle/OwO-Speak.Info.plist" "$STAGED_APP/Contents/Info.plist"
cp "$ROOT_DIR/bundle/owo-core-xpc.Info.plist" "$STAGED_XPC/Contents/Info.plist"
cp "$BIN_DIR/owo-ui" "$STAGED_APP/Contents/MacOS/owo-ui"
cp "$BIN_DIR/owo-speak" "$STAGED_APP/Contents/MacOS/owo-speak"
cp "$BIN_DIR/owo-core-xpc" "$STAGED_XPC/Contents/MacOS/owo-core-xpc"
chmod 0755 \
  "$STAGED_APP/Contents/MacOS/owo-ui" \
  "$STAGED_APP/Contents/MacOS/owo-speak" \
  "$STAGED_XPC/Contents/MacOS/owo-core-xpc"

cp "$ICON_SRC" "$STAGED_APP/Contents/Resources/$ICON_NAME.icns"
cp "$ROOT_DIR/bundle/owo-component.json" "$STAGED_APP/Contents/Resources/owo-component.json"
cp "$ROOT_DIR/.owo-spec/schemas/v1/speak.schema.json" "$STAGED_APP/Contents/Resources/speak.schema.json"
cp "$ROOT_DIR/scripts/uninstall.sh" "$STAGED_APP/Contents/Resources/uninstall.sh"
chmod 0644 \
  "$STAGED_APP/Contents/Info.plist" \
  "$STAGED_XPC/Contents/Info.plist" \
  "$STAGED_APP/Contents/Resources/$ICON_NAME.icns" \
  "$STAGED_APP/Contents/Resources/owo-component.json" \
  "$STAGED_APP/Contents/Resources/speak.schema.json"
chmod 0755 "$STAGED_APP/Contents/Resources/uninstall.sh"

echo "==> Signing embedded App-Sandboxed zero-network XPC service ($SIGN_IDENTITY)"
codesign \
  --force \
  --options runtime \
  ${CODESIGN_EXTRA_ARGS[@]+"${CODESIGN_EXTRA_ARGS[@]}"} \
  --entitlements "$ROOT_DIR/entitlements/owo-core-xpc.entitlements" \
  --sign "$SIGN_IDENTITY" \
  "$STAGED_XPC"

echo "==> Signing sibling owo-speak helper binary ($SIGN_IDENTITY)"
codesign \
  --force \
  --options runtime \
  ${CODESIGN_EXTRA_ARGS[@]+"${CODESIGN_EXTRA_ARGS[@]}"} \
  --entitlements "$ROOT_DIR/entitlements/owo-ui.entitlements" \
  --sign "$SIGN_IDENTITY" \
  "$STAGED_APP/Contents/MacOS/owo-speak"

echo "==> Signing outer OwO Speak.app bundle ($SIGN_IDENTITY)"
codesign \
  --force \
  --options runtime \
  ${CODESIGN_EXTRA_ARGS[@]+"${CODESIGN_EXTRA_ARGS[@]}"} \
  --entitlements "$ROOT_DIR/entitlements/owo-ui.entitlements" \
  --sign "$SIGN_IDENTITY" \
  "$STAGED_APP"

FINAL_APP="$OUT_ROOT/$APP_NAME"
rm -rf "$FINAL_APP"
mv "$STAGED_APP" "$FINAL_APP"

echo "==> Assembled bundle: $FINAL_APP"
"$ROOT_DIR/scripts/audit-zero-net.sh" "$FINAL_APP"
