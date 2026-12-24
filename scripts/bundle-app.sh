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
HARDENED_RUNTIME=1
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
      HARDENED_RUNTIME=1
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

resolve_codesign_identity() {
  if [ -n "$CODESIGN_IDENTITY" ]; then
    if is_adhoc_identity "$CODESIGN_IDENTITY" && [ "$ALLOW_ADHOC" -ne 1 ]; then
      echo "ERROR: signing identity '$CODESIGN_IDENTITY' is ad-hoc/self-signed and rejected unless --allow-adhoc is passed explicitly." >&2
      return 1
    fi
    printf '%s\n' "$CODESIGN_IDENTITY"
    return 0
  fi
  if command -v security >/dev/null 2>&1; then
    local identities dev_id apple_dev
    identities="$(security find-identity -v -p codesigning 2>/dev/null || true)"
    dev_id="$(printf '%s\n' "$identities" | sed -n 's/.*"\(Developer ID Application:[^"]*\)".*/\1/p' | head -n 1)"
    if [ -n "$dev_id" ]; then
      printf '%s\n' "$dev_id"
      return 0
    fi
    apple_dev="$(printf '%s\n' "$identities" | sed -n 's/.*"\(Apple Development:[^"]*\)".*/\1/p' | head -n 1)"
    if [ -n "$apple_dev" ]; then
      printf '%s\n' "$apple_dev"
      return 0
    fi
  fi
  if [ "$ALLOW_ADHOC" -eq 1 ]; then
    printf '%s\n' "-"
    return 0
  fi
  echo "ERROR: No Developer ID Application or Apple Development signing identity found. Set OWO_CODESIGN_IDENTITY, pass --allow-adhoc for local smoke signing, or pass --no-sign for CI." >&2
  return 1
}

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

# Populates SIGN_ARGS with the exact codesign argument vector used by both --print-signing-plan and live signing.
build_signing_args() {
  local identity="$1"
  local team="$2"
  local bundle_id="$3"
  local entitlements_path="${4:-}"

  # macOS 15.7 codesign(1) requires --sign BEFORE --options runtime.
  SIGN_ARGS=(--force --sign "$identity")
  if [ "$HARDENED_RUNTIME" -eq 1 ]; then
    SIGN_ARGS+=(--options runtime)
  fi
  if [ "$identity" != "-" ]; then
    if should_use_timestamp "$identity" "$USE_TIMESTAMP"; then
      SIGN_ARGS+=(--timestamp)
    else
      SIGN_ARGS+=(--timestamp=none)
    fi
  fi
  SIGN_ARGS+=(--identifier "$bundle_id")
  if [ -n "$entitlements_path" ]; then
    SIGN_ARGS+=(--entitlements "$entitlements_path")
  fi
  if ! is_adhoc_identity "$identity"; then
    if [ -z "$team" ]; then
      echo "ERROR: Apple Team ID is required to build Designated Requirement for '$identity'" >&2
      return 1
    fi
    validate_team_id "$team"
    SIGN_ARGS+=(-r "$(build_unified_dr "$bundle_id" "$team")")
  fi
}

if [ "$PRINT_SIGNING_PLAN" -eq 1 ]; then
  [ -f "$DEV_ENTITLEMENTS" ] || { echo "ERROR: missing dev entitlements at $DEV_ENTITLEMENTS" >&2; exit 1; }
  RESOLVED_ID="$(resolve_codesign_identity)"
  RESOLVED_TEAM="$(resolve_team_id "$RESOLVED_ID")"
  build_signing_args "$RESOLVED_ID" "$RESOLVED_TEAM" "$APP_IDENTIFIER" "$DEV_ENTITLEMENTS"
  printf 'codesign'
  for arg in "${SIGN_ARGS[@]}"; do
    printf ' %s' "$arg"
  done
  printf '\n'
  exit 0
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
  RESOLVED_ID="$(resolve_codesign_identity)"
  RESOLVED_TEAM="$(resolve_team_id "$RESOLVED_ID")"

  # Sign inner XPC service before outer app bundle so deep strict verification passes.
  build_signing_args "$RESOLVED_ID" "$RESOLVED_TEAM" "$XPC_IDENTIFIER" ""
  codesign "${SIGN_ARGS[@]}" "$XPC_BUNDLE_DIR"
  codesign --verify --strict -v "$XPC_BUNDLE_DIR"
  if ! is_adhoc_identity "$RESOLVED_ID"; then
    verify_signed_bundle_dr "$XPC_BUNDLE_DIR" "$XPC_IDENTIFIER" "$RESOLVED_TEAM"
  else
    verify_signed_bundle_hr "$XPC_BUNDLE_DIR"
  fi

  build_signing_args "$RESOLVED_ID" "$RESOLVED_TEAM" "$APP_IDENTIFIER" "$DEV_ENTITLEMENTS"
  codesign "${SIGN_ARGS[@]}" "$BUNDLE_DIR"

  codesign --verify --deep --strict -v "$BUNDLE_DIR"
  if ! is_adhoc_identity "$RESOLVED_ID"; then
    verify_signed_bundle_dr "$BUNDLE_DIR" "$APP_IDENTIFIER" "$RESOLVED_TEAM"
  else
    verify_signed_bundle_hr "$BUNDLE_DIR"
  fi
fi

echo "Assembled $BUNDLE_DIR"
