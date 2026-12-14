#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY_PATH="${1:-$ROOT_DIR/.build/release/owo-speak}"
XPC_BINARY_PATH="${2:-$ROOT_DIR/.build/release/owo-core-xpc}"
OUT_DIR="${3:-$ROOT_DIR/.build/release}"
BUNDLE_DIR="$OUT_DIR/OwO Speak.app"
XPC_BUNDLE_DIR="$BUNDLE_DIR/Contents/XPCServices/dev.owo-workshop.owo-core-xpc.xpc"
CODESIGN_IDENTITY="${OWO_CODESIGN_IDENTITY:--}"

if [ "$#" -eq 0 ] && { [ ! -x "$BINARY_PATH" ] || [ ! -x "$XPC_BINARY_PATH" ]; }; then
  (cd "$ROOT_DIR" && swift build -c release --product owo-speak && swift build -c release --product owo-core-xpc)
fi

if [ ! -x "$BINARY_PATH" ]; then
  echo "ERROR: executable binary not found at $BINARY_PATH" >&2
  exit 1
fi

if [ ! -x "$XPC_BINARY_PATH" ]; then
  echo "ERROR: XPC executable binary not found at $XPC_BINARY_PATH" >&2
  exit 1
fi

rm -rf "$BUNDLE_DIR"
mkdir -p \
  "$BUNDLE_DIR/Contents/MacOS" \
  "$BUNDLE_DIR/Contents/Resources" \
  "$XPC_BUNDLE_DIR/Contents/MacOS"

install -m 0755 "$BINARY_PATH" "$BUNDLE_DIR/Contents/MacOS/owo-speak"
install -m 0644 "$ROOT_DIR/Packaging/Info.plist" "$BUNDLE_DIR/Contents/Info.plist"
install -m 0644 "$ROOT_DIR/owo-component.json" "$BUNDLE_DIR/Contents/Resources/owo-component.json"

install -m 0755 "$XPC_BINARY_PATH" "$XPC_BUNDLE_DIR/Contents/MacOS/owo-core-xpc"
install -m 0644 "$ROOT_DIR/Packaging/XPC-Info.plist" "$XPC_BUNDLE_DIR/Contents/Info.plist"

plutil -lint "$BUNDLE_DIR/Contents/Info.plist"
plutil -lint "$XPC_BUNDLE_DIR/Contents/Info.plist"

# Sign inner XPC service before outer app bundle so deep strict verification passes.
codesign --force --sign "$CODESIGN_IDENTITY" "$XPC_BUNDLE_DIR"
codesign --force --sign "$CODESIGN_IDENTITY" "$BUNDLE_DIR"
codesign --verify --deep --strict "$BUNDLE_DIR"

echo "Assembled $BUNDLE_DIR"
