#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODESIGN_IDENTITY="${OWO_CODESIGN_IDENTITY:--}"
BUNDLE_VERSION=""
NO_SIGN=0
HARDENED_RUNTIME=0
POSITIONAL=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERROR: --version requires a non-empty version string" >&2
        exit 2
      fi
      BUNDLE_VERSION="$2"
      shift 2
      ;;
    --no-sign)
      NO_SIGN=1
      shift
      ;;
    --hardened-runtime)
      HARDENED_RUNTIME=1
      shift
      ;;
    --)
      shift
      while [ "$#" -gt 0 ]; do
        POSITIONAL+=("$1")
        shift
      done
      ;;
    -*)
      echo "ERROR: unknown flag '$1'. Usage: $0 [--version <VER>] [--no-sign] [--hardened-runtime] [BINARY_PATH [XPC_BINARY_PATH [OUT_DIR]]]" >&2
      exit 2
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

BINARY_PATH="${POSITIONAL[0]:-$ROOT_DIR/.build/release/owo-speak}"
XPC_BINARY_PATH="${POSITIONAL[1]:-$ROOT_DIR/.build/release/owo-core-xpc}"
OUT_DIR="${POSITIONAL[2]:-$ROOT_DIR/.build/release}"
BUNDLE_DIR="$OUT_DIR/OwO Speak.app"
XPC_BUNDLE_DIR="$BUNDLE_DIR/Contents/XPCServices/dev.owo-workshop.owo-core-xpc.xpc"

if [ "${#POSITIONAL[@]}" -eq 0 ] && { [ ! -x "$BINARY_PATH" ] || [ ! -x "$XPC_BINARY_PATH" ]; }; then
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

if [ ! -f "$ROOT_DIR/Packaging/AppIcon.icns" ]; then
  echo "ERROR: AppIcon.icns not found at $ROOT_DIR/Packaging/AppIcon.icns" >&2
  exit 1
fi

rm -rf "$BUNDLE_DIR"
install -d -m 0755 \
  "$BUNDLE_DIR" \
  "$BUNDLE_DIR/Contents" \
  "$BUNDLE_DIR/Contents/MacOS" \
  "$BUNDLE_DIR/Contents/Resources" \
  "$BUNDLE_DIR/Contents/XPCServices" \
  "$XPC_BUNDLE_DIR" \
  "$XPC_BUNDLE_DIR/Contents" \
  "$XPC_BUNDLE_DIR/Contents/MacOS"

install -m 0755 "$BINARY_PATH" "$BUNDLE_DIR/Contents/MacOS/owo-speak"
install -m 0644 "$ROOT_DIR/Packaging/Info.plist" "$BUNDLE_DIR/Contents/Info.plist"
install -m 0644 "$ROOT_DIR/Packaging/AppIcon.icns" "$BUNDLE_DIR/Contents/Resources/AppIcon.icns"
install -m 0644 "$ROOT_DIR/owo-component.json" "$BUNDLE_DIR/Contents/Resources/owo-component.json"
# compare-wispr: the file OwO Macros' ⌘O ×2 runs, plus the modules it imports from compare-wispr-lib/.
install -d -m 0755 "$BUNDLE_DIR/Contents/Resources/scripts/compare-wispr-lib"
install -m 0755 "$ROOT_DIR/scripts/compare-wispr/compare-wispr" "$BUNDLE_DIR/Contents/Resources/scripts/compare-wispr"
install -m 0644 "$ROOT_DIR/scripts/compare-wispr/runner.py" "$ROOT_DIR/scripts/compare-wispr/wispr.py" \
  "$BUNDLE_DIR/Contents/Resources/scripts/compare-wispr-lib/"

install -m 0755 "$XPC_BINARY_PATH" "$XPC_BUNDLE_DIR/Contents/MacOS/owo-core-xpc"
install -m 0644 "$ROOT_DIR/Packaging/XPC-Info.plist" "$XPC_BUNDLE_DIR/Contents/Info.plist"

if [ -n "$BUNDLE_VERSION" ]; then
  plutil -replace CFBundleShortVersionString -string "$BUNDLE_VERSION" "$BUNDLE_DIR/Contents/Info.plist"
  plutil -replace CFBundleVersion -string "$BUNDLE_VERSION" "$BUNDLE_DIR/Contents/Info.plist"
  plutil -replace CFBundleShortVersionString -string "$BUNDLE_VERSION" "$XPC_BUNDLE_DIR/Contents/Info.plist"
  plutil -replace CFBundleVersion -string "$BUNDLE_VERSION" "$XPC_BUNDLE_DIR/Contents/Info.plist"
  chmod 0644 "$BUNDLE_DIR/Contents/Info.plist" "$XPC_BUNDLE_DIR/Contents/Info.plist"
fi

[ -s "$BUNDLE_DIR/Contents/Resources/AppIcon.icns" ] || { echo "ERROR: missing AppIcon.icns in $BUNDLE_DIR/Contents/Resources" >&2; exit 1; }
plutil -lint "$BUNDLE_DIR/Contents/Info.plist"
plutil -lint "$XPC_BUNDLE_DIR/Contents/Info.plist"

# Enforce strict 0755 dirs/executables, 0644 files, and zero group/other write bits.
chmod -R go-w "$BUNDLE_DIR"

if [ "$NO_SIGN" -eq 0 ]; then
  CODESIGN_ARGS=(--force --sign "$CODESIGN_IDENTITY")
  if [ "$HARDENED_RUNTIME" -eq 1 ]; then
    CODESIGN_ARGS+=(--options runtime --timestamp)
  fi
  # Sign inner XPC service before outer app bundle so deep strict verification passes.
  codesign "${CODESIGN_ARGS[@]}" "$XPC_BUNDLE_DIR"
  codesign "${CODESIGN_ARGS[@]}" "$BUNDLE_DIR"
  codesign --verify --deep --strict "$BUNDLE_DIR"
fi

echo "Assembled $BUNDLE_DIR"
