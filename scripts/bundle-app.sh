#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=signing-common.sh
source "$ROOT_DIR/scripts/signing-common.sh"
CODESIGN_IDENTITY="${OWO_CODESIGN_IDENTITY:-${OWO_DEV_CERT:-}}"
TEAM_ID="${OWO_TEAM_ID:-${OWO_DEVELOPMENT_TEAM:-${APPLE_TEAM_ID:-}}}"
DEV_ENTITLEMENTS="$ROOT_DIR/Packaging/OwOSpeak-Dev.entitlements"
APP_IDENTIFIER="dev.owo-workshop.owo-speak"
XPC_IDENTIFIER="dev.owo-workshop.owo-core-xpc"
BUNDLE_VERSION=""
BUNDLE_BUILD_VERSION=""
NO_SIGN=0
ALLOW_ADHOC=0
USE_TIMESTAMP=0
PRINT_SIGNING_PLAN=0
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
    --version=*)
      BUNDLE_VERSION="${1#--version=}"
      if [ -z "$BUNDLE_VERSION" ]; then
        echo "ERROR: --version requires a non-empty version string" >&2
        exit 2
      fi
      shift
      ;;
    --bundle-version)
      if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERROR: --bundle-version requires a non-empty version string" >&2
        exit 2
      fi
      BUNDLE_BUILD_VERSION="$2"
      shift 2
      ;;
    --bundle-version=*)
      BUNDLE_BUILD_VERSION="${1#--bundle-version=}"
      if [ -z "$BUNDLE_BUILD_VERSION" ]; then
        echo "ERROR: --bundle-version requires a non-empty version string" >&2
        exit 2
      fi
      shift
      ;;
    --no-sign)
      NO_SIGN=1
      shift
      ;;
    --allow-adhoc)
      ALLOW_ADHOC=1
      shift
      ;;
    --hardened-runtime)
      # Preserved CLI contract: Hardened Runtime (--options runtime) is always enabled.
      shift
      ;;
    --timestamp)
      USE_TIMESTAMP=1
      shift
      ;;
    --team-id)
      if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERROR: --team-id requires a non-empty Apple Team ID" >&2
        exit 2
      fi
      validate_team_id "$2"
      TEAM_ID="$2"
      shift 2
      ;;
    --print-signing-plan)
      PRINT_SIGNING_PLAN=1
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
      echo "ERROR: unknown flag '$1'. Usage: $0 [--version <VER>] [--bundle-version <VER>] [--no-sign] [--allow-adhoc] [--hardened-runtime] [--timestamp] [--team-id <ID>] [--print-signing-plan] [BINARY_PATH [XPC_BINARY_PATH [OUT_DIR]]]" >&2
      exit 2
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [ -n "$TEAM_ID" ]; then
  validate_team_id "$TEAM_ID"
fi

MISSING_CERT_HINT="Set OWO_CODESIGN_IDENTITY, pass --allow-adhoc for local smoke signing, or pass --no-sign for CI."

resolve_build_commit() {
  local override sha
  override="$(printf '%s' "${OWO_BUILD_COMMIT:-}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
  if [ -n "$override" ]; then
    printf '%s\n' "$override"
    return 0
  fi
  sha="$(git -C "$ROOT_DIR" rev-parse --short HEAD 2>/dev/null || true)"
  if [ -z "$sha" ]; then
    printf '%s\n' "unknown"
    return 0
  fi
  if [ -n "$(git -C "$ROOT_DIR" status --porcelain 2>/dev/null || true)" ]; then
    sha="${sha}-dirty"
  fi
  printf '%s\n' "$sha"
}

if [ "$PRINT_SIGNING_PLAN" -eq 1 ]; then
  [ -f "$DEV_ENTITLEMENTS" ] || { echo "ERROR: missing dev entitlements at $DEV_ENTITLEMENTS" >&2; exit 1; }
  RESOLVED_ID="$(resolve_signing_identity "$CODESIGN_IDENTITY" "$ALLOW_ADHOC" "$MISSING_CERT_HINT")"
  RESOLVED_TEAM="$(resolve_team_id "$RESOLVED_ID")"
  build_codesign_args "$RESOLVED_ID" "$RESOLVED_TEAM" "$APP_IDENTIFIER" "$USE_TIMESTAMP" "$DEV_ENTITLEMENTS"
  printf 'codesign'
  for arg in "${SIGN_ARGS[@]}"; do
    printf ' %s' "$arg"
  done
  printf '\n'
  exit 0
fi

# Fail closed before swift build or clobbering an existing signed $BUNDLE_DIR.
RESOLVED_ID=""
RESOLVED_TEAM=""
if [ "$NO_SIGN" -eq 0 ]; then
  RESOLVED_ID="$(resolve_signing_identity "$CODESIGN_IDENTITY" "$ALLOW_ADHOC" "$MISSING_CERT_HINT")"
  RESOLVED_TEAM="$(resolve_team_id "$RESOLVED_ID")"
fi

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

if [ ! -f "$DEV_ENTITLEMENTS" ]; then
  echo "ERROR: OwOSpeak-Dev.entitlements not found at $DEV_ENTITLEMENTS" >&2
  exit 1
fi

# Resolve commit before creating $BUNDLE_DIR so an unignored output path inside $ROOT_DIR never triggers false -dirty.
BUILD_COMMIT="$(resolve_build_commit)"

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

install -m 0755 "$XPC_BINARY_PATH" "$XPC_BUNDLE_DIR/Contents/MacOS/owo-core-xpc"
install -m 0644 "$ROOT_DIR/Packaging/XPC-Info.plist" "$XPC_BUNDLE_DIR/Contents/Info.plist"

if [ -n "$BUNDLE_VERSION" ]; then
  plutil -replace CFBundleShortVersionString -string "$BUNDLE_VERSION" "$BUNDLE_DIR/Contents/Info.plist"
  plutil -replace CFBundleVersion -string "$BUNDLE_VERSION" "$BUNDLE_DIR/Contents/Info.plist"
  plutil -replace CFBundleShortVersionString -string "$BUNDLE_VERSION" "$XPC_BUNDLE_DIR/Contents/Info.plist"
  plutil -replace CFBundleVersion -string "$BUNDLE_VERSION" "$XPC_BUNDLE_DIR/Contents/Info.plist"
  chmod 0644 "$BUNDLE_DIR/Contents/Info.plist" "$XPC_BUNDLE_DIR/Contents/Info.plist"
fi

if [ -n "$BUNDLE_BUILD_VERSION" ]; then
  plutil -replace CFBundleVersion -string "$BUNDLE_BUILD_VERSION" "$BUNDLE_DIR/Contents/Info.plist"
  plutil -replace CFBundleVersion -string "$BUNDLE_BUILD_VERSION" "$XPC_BUNDLE_DIR/Contents/Info.plist"
  chmod 0644 "$BUNDLE_DIR/Contents/Info.plist" "$XPC_BUNDLE_DIR/Contents/Info.plist"
fi

plutil -replace OwoBuildCommit -string "$BUILD_COMMIT" "$BUNDLE_DIR/Contents/Info.plist"
chmod 0644 "$BUNDLE_DIR/Contents/Info.plist"

[ -s "$BUNDLE_DIR/Contents/Resources/AppIcon.icns" ] || { echo "ERROR: missing AppIcon.icns in $BUNDLE_DIR/Contents/Resources" >&2; exit 1; }
plutil -lint "$BUNDLE_DIR/Contents/Info.plist"
plutil -lint "$XPC_BUNDLE_DIR/Contents/Info.plist"

# Enforce strict 0755 dirs/executables, 0644 files, and zero group/other write bits.
chmod -R go-w "$BUNDLE_DIR"
xattr -cr "$BUNDLE_DIR"

if [ "$NO_SIGN" -eq 0 ]; then
  # Sign inner XPC service before outer app bundle so deep strict verification passes.
  build_codesign_args "$RESOLVED_ID" "$RESOLVED_TEAM" "$XPC_IDENTIFIER" "$USE_TIMESTAMP" ""
  codesign "${SIGN_ARGS[@]}" "$XPC_BUNDLE_DIR"
  codesign --verify --strict -v "$XPC_BUNDLE_DIR"
  verify_signed_bundle "$XPC_BUNDLE_DIR" "$RESOLVED_ID" "$XPC_IDENTIFIER" "$RESOLVED_TEAM"

  build_codesign_args "$RESOLVED_ID" "$RESOLVED_TEAM" "$APP_IDENTIFIER" "$USE_TIMESTAMP" "$DEV_ENTITLEMENTS"
  codesign "${SIGN_ARGS[@]}" "$BUNDLE_DIR"

  codesign --verify --deep --strict -v "$BUNDLE_DIR"
  verify_signed_bundle "$BUNDLE_DIR" "$RESOLVED_ID" "$APP_IDENTIFIER" "$RESOLVED_TEAM"
fi

echo "Assembled $BUNDLE_DIR"
