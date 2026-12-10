#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TARGET_TRIPLE="aarch64-apple-darwin"
OUT_ROOT="${OWO_BUNDLE_OUT_DIR:-$ROOT_DIR/target/bundle}"
APP_NAME="OwO Speak.app"
XPC_NAME="dev.constdecimalserrno.owo-speak.core.xpc"
CAM_EXT_NAME="dev.constdecimalserrno.owo-speak.camera-extension.systemextension"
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
  "$ROOT_DIR/bundle/owo-camera-extension.Info.plist" \
  "$ROOT_DIR/entitlements/owo-ui.entitlements" \
  "$ROOT_DIR/entitlements/owo-core-xpc.entitlements" \
  "$ROOT_DIR/entitlements/owo-camera-extension.entitlements"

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

echo "==> Building Apple Silicon release CMIOExtension (OwOCameraExtension)"
swift build \
  --package-path "$ROOT_DIR/camera-extension" \
  -c release \
  --arch arm64 \
  --product OwOCameraExtension
CAM_EXT_BIN_DIR="$(swift build --package-path "$ROOT_DIR/camera-extension" -c release --arch arm64 --show-bin-path)"
CAM_EXT_BIN="$CAM_EXT_BIN_DIR/OwOCameraExtension"
if [ ! -x "$CAM_EXT_BIN" ]; then
  echo "ERROR: expected release binary missing: $CAM_EXT_BIN" >&2
  exit 1
fi

mkdir -p "$OUT_ROOT"
chmod 0700 "$OUT_ROOT"
STAGING_DIR="$(mktemp -d "$OUT_ROOT/.staging-XXXXXX")"
cleanup() {
  rm -rf "$STAGING_DIR"
}
trap cleanup EXIT

STAGED_APP="$STAGING_DIR/$APP_NAME"
STAGED_XPC="$STAGED_APP/Contents/XPCServices/$XPC_NAME"
STAGED_CAM_EXT="$STAGED_APP/Contents/Library/SystemExtensions/$CAM_EXT_NAME"

mkdir -p \
  "$STAGED_APP/Contents/MacOS" \
  "$STAGED_XPC/Contents/MacOS" \
  "$STAGED_CAM_EXT/Contents/MacOS" \
  "$STAGED_APP/Contents/Resources"

cp "$ROOT_DIR/bundle/OwO-Speak.Info.plist" "$STAGED_APP/Contents/Info.plist"
cp "$ROOT_DIR/bundle/owo-core-xpc.Info.plist" "$STAGED_XPC/Contents/Info.plist"
cp "$ROOT_DIR/bundle/owo-camera-extension.Info.plist" "$STAGED_CAM_EXT/Contents/Info.plist"
cp "$BIN_DIR/owo-ui" "$STAGED_APP/Contents/MacOS/owo-ui"
cp "$BIN_DIR/owo-speak" "$STAGED_APP/Contents/MacOS/owo-speak"
cp "$BIN_DIR/owo-core-xpc" "$STAGED_XPC/Contents/MacOS/owo-core-xpc"
cp "$CAM_EXT_BIN" "$STAGED_CAM_EXT/Contents/MacOS/OwOCameraExtension"
chmod 0755 \
  "$STAGED_APP/Contents/MacOS/owo-ui" \
  "$STAGED_APP/Contents/MacOS/owo-speak" \
  "$STAGED_XPC/Contents/MacOS/owo-core-xpc" \
  "$STAGED_CAM_EXT/Contents/MacOS/OwOCameraExtension"

cp "$ICON_SRC" "$STAGED_APP/Contents/Resources/$ICON_NAME.icns"
cp "$ROOT_DIR/bundle/owo-component.json" "$STAGED_APP/Contents/Resources/owo-component.json"
cp "$ROOT_DIR/.owo-spec/schemas/v1/speak.schema.json" "$STAGED_APP/Contents/Resources/speak.schema.json"
cp "$ROOT_DIR/scripts/uninstall.sh" "$STAGED_APP/Contents/Resources/uninstall.sh"
chmod 0644 \
  "$STAGED_APP/Contents/Info.plist" \
  "$STAGED_XPC/Contents/Info.plist" \
  "$STAGED_CAM_EXT/Contents/Info.plist" \
  "$STAGED_APP/Contents/Resources/$ICON_NAME.icns" \
  "$STAGED_APP/Contents/Resources/owo-component.json" \
  "$STAGED_APP/Contents/Resources/speak.schema.json"
chmod 0755 "$STAGED_APP/Contents/Resources/uninstall.sh"

echo "==> Staging UI surface bundle into Contents/Resources/ui"
python3 - "$ROOT_DIR" "$STAGED_APP" <<'PY'
import hashlib
import json
import os
import plistlib
import re
import shutil
import stat
import sys
from pathlib import Path

root_dir = Path(sys.argv[1])
staged_app = Path(sys.argv[2])

manifest_path = root_dir / "bundle" / "owo-component.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
ui_surface = manifest.get("ui_surface") or {}
surface = ui_surface.get("surface", "")
raw_bundle_dir = (ui_surface.get("bundle_dir") or "").strip()

if not raw_bundle_dir or raw_bundle_dir.startswith("/") or "\\" in raw_bundle_dir:
    sys.exit(f"ERROR: invalid ui_surface.bundle_dir in {manifest_path}: {raw_bundle_dir!r}")
parts = [p for p in raw_bundle_dir.split("/") if p != ""]
if any(p in (".", "..") for p in parts) or len(parts) < 3 or parts[:2] != ["Contents", "Resources"]:
    sys.exit(f"ERROR: ui_surface.bundle_dir must live under Contents/Resources/: {raw_bundle_dir!r}")

with (root_dir / "bundle" / "OwO-Speak.Info.plist").open("rb") as f:
    app_version = plistlib.load(f)["CFBundleShortVersionString"]

src_ui_dir = root_dir / "bundle" / "ui"
if not src_ui_dir.exists() or stat.S_ISLNK(os.lstat(src_ui_dir).st_mode) or not src_ui_dir.is_dir():
    sys.exit(f"ERROR: UI source directory missing or symlink: {src_ui_dir}")

dest_ui_dir = staged_app.joinpath(*parts)
dest_ui_dir.mkdir(parents=True, exist_ok=True)
os.chmod(dest_ui_dir, 0o755)

files_manifest: dict[str, dict[str, object]] = {}

def copy_tree_no_symlinks(src_dir: Path, dst_dir: Path) -> None:
    for entry in sorted(os.scandir(src_dir), key=lambda e: e.name):
        if entry.name.startswith(".") or not re.fullmatch(r"[A-Za-z0-9._-]+", entry.name):
            sys.exit(f"ERROR: disallowed UI bundle filename: {src_dir / entry.name}")
        if src_dir == src_ui_dir and entry.name == "bundle-manifest.json":
            sys.exit(f"ERROR: generated file must not exist in UI source tree: {src_dir / entry.name}")
        src_path = Path(entry.path)
        st = os.lstat(src_path)
        if stat.S_ISLNK(st.st_mode):
            sys.exit(f"ERROR: symlink not allowed in UI bundle source: {src_path}")
        dst_path = dst_dir / entry.name
        if stat.S_ISDIR(st.st_mode):
            dst_path.mkdir(parents=True, exist_ok=True)
            os.chmod(dst_path, 0o755)
            copy_tree_no_symlinks(src_path, dst_path)
        elif stat.S_ISREG(st.st_mode):
            shutil.copyfile(src_path, dst_path)
            os.chmod(dst_path, 0o644)
            rel = dst_path.relative_to(dest_ui_dir).as_posix()
            data = dst_path.read_bytes()
            files_manifest[rel] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        else:
            sys.exit(f"ERROR: unsupported entry in UI bundle source: {src_path}")

copy_tree_no_symlinks(src_ui_dir, dest_ui_dir)

if "index.html" not in files_manifest:
    sys.exit(f"ERROR: UI bundle source {src_ui_dir} must contain index.html")

bundle_manifest = {
    "schemaVersion": 1,
    "surface": surface,
    "version": app_version,
    "entry": "index.html",
    "files": files_manifest,
}
bm_path = dest_ui_dir / "bundle-manifest.json"
bm_path.write_text(json.dumps(bundle_manifest, indent=2) + "\n", encoding="utf-8")
os.chmod(bm_path, 0o644)
PY

echo "==> Signing embedded App-Sandboxed zero-network XPC service ($SIGN_IDENTITY)"
codesign \
  --force \
  --options runtime \
  ${CODESIGN_EXTRA_ARGS[@]+"${CODESIGN_EXTRA_ARGS[@]}"} \
  --entitlements "$ROOT_DIR/entitlements/owo-core-xpc.entitlements" \
  --sign "$SIGN_IDENTITY" \
  "$STAGED_XPC"

echo "==> Signing embedded App-Sandboxed zero-network CMIOExtension ($SIGN_IDENTITY)"
if [ "$SIGN_IDENTITY" = "-" ]; then
  echo "    (ad-hoc signed; macOS SIP requires Developer ID + System Extension provisioning profile to activate)"
fi
codesign \
  --force \
  --options runtime \
  ${CODESIGN_EXTRA_ARGS[@]+"${CODESIGN_EXTRA_ARGS[@]}"} \
  --entitlements "$ROOT_DIR/entitlements/owo-camera-extension.entitlements" \
  --sign "$SIGN_IDENTITY" \
  "$STAGED_CAM_EXT"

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
