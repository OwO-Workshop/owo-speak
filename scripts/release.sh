#!/bin/bash
# Builds, audits, zips and publishes OwO Speak.app as GitHub release v<CFBundleShortVersionString>.
# Signing identity comes only from CODESIGN_IDENTITY (default "-" ad-hoc). A stable identity keeps
# macOS privacy grants (Accessibility, Microphone) valid across versions; ad-hoc ones reset per build.
# Usage: CODESIGN_IDENTITY=<sha1> ./scripts/release.sh   (from a clean checkout of origin/main)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' bundle/OwO-Speak.Info.plist)"
TAG="v$VERSION"
APP="${OWO_BUNDLE_OUT_DIR:-$ROOT_DIR/target/bundle}/OwO Speak.app"
OUT_DIR="$ROOT_DIR/target/release-assets"
ZIP_NAME="OwO-Speak-$VERSION-arm64.zip"

if [ -n "$(git status --porcelain)" ]; then
  echo "ERROR: working tree is dirty; release only from a clean checkout" >&2
  exit 1
fi
git fetch -q origin
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
  echo "ERROR: HEAD is not origin/main; release only what is merged" >&2
  exit 1
fi
if [ -n "$(git ls-remote --tags origin "refs/tags/$TAG")" ]; then
  echo "ERROR: tag $TAG already exists; bump CFBundleShortVersionString first" >&2
  exit 1
fi

# bundle-app.sh fails closed on a missing icon and ends with audit-zero-net.sh.
./scripts/bundle-app.sh

mkdir -p "$OUT_DIR"
chmod 0700 "$OUT_DIR"
rm -f "$OUT_DIR/$ZIP_NAME" "$OUT_DIR/$ZIP_NAME.sha256"
ditto -c -k --keepParent "$APP" "$OUT_DIR/$ZIP_NAME"
(cd "$OUT_DIR" && shasum -a 256 "$ZIP_NAME" > "$ZIP_NAME.sha256")
cat "$OUT_DIR/$ZIP_NAME.sha256"

if [ "${CODESIGN_IDENTITY:--}" = "-" ]; then
  SIGNING_NOTE="Ad-hoc signed: macOS privacy grants must be re-approved after each update."
else
  SIGNING_NOTE="Signed with a stable development identity so privacy grants survive updates."
fi

NOTES="$(cat <<NOTES_EOF
OwO Speak $VERSION for Apple Silicon Macs (macOS 15+).

$SIGNING_NOTE Not notarized: install with the README command (command-line downloads carry no quarantine flag).

Install: see the README "Install" section. Verify with \`shasum -a 256 -c $ZIP_NAME.sha256\`.
NOTES_EOF
)"

gh release create "$TAG" \
  --target "$(git rev-parse HEAD)" \
  --title "OwO Speak $VERSION" \
  --notes "$NOTES" \
  "$OUT_DIR/$ZIP_NAME" "$OUT_DIR/$ZIP_NAME.sha256"
