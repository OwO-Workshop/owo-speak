#!/bin/bash
# Local dry-run packager for OwO Speak.app: builds, audits zero-network invariants, and creates
# OwO-Speak-<CFBundleShortVersionString>-arm64.dmg + SHA256SUMS.txt under target/release-assets/.
# GitHub Releases are published exclusively by CI (.github/workflows/release.yml) on annotated v* tags.
# Usage: [CODESIGN_IDENTITY=<identity>] ./scripts/release.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' bundle/OwO-Speak.Info.plist)"
XPC_VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' bundle/owo-core-xpc.Info.plist)"
CAM_EXT_VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' bundle/owo-camera-extension.Info.plist)"
if [ "$VERSION" != "$XPC_VERSION" ] || [ "$VERSION" != "$CAM_EXT_VERSION" ]; then
  echo "ERROR: Info.plist version mismatch (app=$VERSION, xpc=$XPC_VERSION, camera-ext=$CAM_EXT_VERSION)" >&2
  exit 1
fi

APP="${OWO_BUNDLE_OUT_DIR:-$ROOT_DIR/target/bundle}/OwO Speak.app"
OUT_DIR="${OWO_RELEASE_OUT_DIR:-$ROOT_DIR/target/release-assets}"
DMG_NAME="OwO-Speak-${VERSION}-arm64.dmg"

./scripts/bundle-app.sh

mkdir -p -- "$OUT_DIR"
chmod 0700 "$OUT_DIR"

STAGING_DIR="$(mktemp -d "$OUT_DIR/.dmg-stage-XXXXXX")"
cleanup() {
  rm -rf -- "$STAGING_DIR"
}
trap cleanup EXIT INT TERM

ditto "$APP" "$STAGING_DIR/OwO Speak.app"
ln -s /Applications "$STAGING_DIR/Applications"

rm -f -- "$OUT_DIR/$DMG_NAME" "$OUT_DIR/SHA256SUMS.txt"
hdiutil create \
  -volname "OwO Speak" \
  -srcfolder "$STAGING_DIR" \
  -ov \
  -format UDZO \
  "$OUT_DIR/$DMG_NAME" >/dev/null

(cd "$OUT_DIR" && shasum -a 256 -- "$DMG_NAME" > SHA256SUMS.txt && shasum -a 256 -c SHA256SUMS.txt)
cat "$OUT_DIR/SHA256SUMS.txt"

cat <<EOF

Local dry-run DMG packaged at: $OUT_DIR/$DMG_NAME
GitHub Releases are published exclusively by CI (.github/workflows/release.yml).
To publish v$VERSION, push an annotated tag from origin/main:
  git tag -a "v$VERSION" -m "v$VERSION" && git push origin "v$VERSION"
EOF
