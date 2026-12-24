#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=signing-common.sh
source "$ROOT_DIR/scripts/signing-common.sh"
PROJECT_PATH="$ROOT_DIR/Xcode/OwOSpeak.xcodeproj"
SCHEME="OwO Speak"
CONFIGURATION="Release"

UNSIGNED=0
ALLOW_ADHOC=0
USE_TIMESTAMP=0
OUT_DIR="$ROOT_DIR/.build/xcode-release"
DERIVED_DATA=""
BUNDLE_VERSION="${OWO_RELEASE_VERSION:-}"
BUNDLE_BUILD_VERSION=""
TEAM_ID="${OWO_TEAM_ID:-${OWO_DEVELOPMENT_TEAM:-${APPLE_TEAM_ID:-}}}"
SIGN_IDENTITY="${OWO_CODESIGN_IDENTITY:-${OWO_DEV_CERT:-}}"
NOTARIZE_PROFILE="${OWO_NOTARIZE_PROFILE:-}"
LINT_ENTITLEMENTS_PATH=""
RUN_LINT=0
PRINT_SIGNING_PLAN=0
MISSING_CERT_HINT="Set OWO_CODESIGN_IDENTITY, pass --sign-identity, pass --allow-adhoc for local smoke signing, or pass --unsigned for CI."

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

usage() {
  cat <<'EOF'
Usage: scripts/build-release-app.sh [OPTIONS]

Builds OwO Speak.app (with embedded owo-core-xpc.xpc and OwO Speak Camera Extension .systemextension)
via Xcode/OwOSpeak.xcodeproj.

Options:
  --unsigned                      Build without code signing (CI / local compile verification)
  --allow-adhoc                   Allow ad-hoc ("-") or self-signed ("OwO Dev") local smoke signing
  --out <dir>                     Output directory for OwO Speak.app (default: .build/xcode-release)
  --version <ver>                 Set CFBundleShortVersionString and CFBundleVersion across bundles
  --bundle-version <ver>          Override CFBundleVersion independently across bundles
  --timestamp                     Opt into Apple TSA --timestamp (default: on for Developer ID Application*, off otherwise)
  --team-id <id>                  Override DEVELOPMENT_TEAM (or set OWO_TEAM_ID / OWO_DEVELOPMENT_TEAM / APPLE_TEAM_ID)
  --sign-identity <identity>      Developer ID Application identity for inside-out Hardened Runtime signing
  --notarize-profile <profile>    keychain profile for xcrun notarytool submit --wait + stapler staple
  --lint-entitlements [script]    Run lint-entitlements.sh --artifacts against the built app output dir
  --configuration <Debug|Release> Xcode build configuration (default: Release)
  --print-signing-plan            Print resolved codesign arguments for the app bundle and exit
  -h, --help                      Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --unsigned)
      UNSIGNED=1
      shift
      ;;
    --allow-adhoc)
      ALLOW_ADHOC=1
      shift
      ;;
    --timestamp)
      USE_TIMESTAMP=1
      shift
      ;;
    --out)
      [ "$#" -ge 2 ] || { echo "ERROR: --out requires a directory" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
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
    --team-id)
      if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERROR: --team-id requires a non-empty Apple Team ID" >&2
        exit 2
      fi
      validate_team_id "$2"
      TEAM_ID="$2"
      shift 2
      ;;
    --sign-identity)
      if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERROR: --sign-identity requires a non-empty signing identity" >&2
        exit 2
      fi
      SIGN_IDENTITY="$2"
      shift 2
      ;;
    --sign-identity=*)
      SIGN_IDENTITY="${1#--sign-identity=}"
      if [ -z "$SIGN_IDENTITY" ]; then
        echo "ERROR: --sign-identity requires a non-empty signing identity" >&2
        exit 2
      fi
      shift
      ;;
    --notarize-profile)
      [ "$#" -ge 2 ] || { echo "ERROR: --notarize-profile requires a notarytool keychain profile" >&2; exit 2; }
      NOTARIZE_PROFILE="$2"
      shift 2
      ;;
    --lint-entitlements)
      RUN_LINT=1
      if [ "$#" -ge 2 ] && [[ "$2" != --* ]]; then
        LINT_ENTITLEMENTS_PATH="$2"
        shift 2
      else
        shift
      fi
      ;;
    --configuration)
      [ "$#" -ge 2 ] || { echo "ERROR: --configuration requires Debug or Release" >&2; exit 2; }
      CONFIGURATION="$2"
      shift 2
      ;;
    --print-signing-plan)
      PRINT_SIGNING_PLAN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ -n "$TEAM_ID" ]; then
  validate_team_id "$TEAM_ID"
fi

if [ "$PRINT_SIGNING_PLAN" -eq 1 ]; then
  SIGN_IDENTITY="$(resolve_signing_identity "$SIGN_IDENTITY" "$ALLOW_ADHOC" "$MISSING_CERT_HINT")"
  RESOLVED_TEAM="$(resolve_team_id "$SIGN_IDENTITY")"
  build_codesign_args "$SIGN_IDENTITY" "$RESOLVED_TEAM" "dev.owo-workshop.owo-speak" "$USE_TIMESTAMP" ""
  printf 'codesign'
  for arg in "${SIGN_ARGS[@]}"; do
    printf ' %s' "$arg"
  done
  printf '\n'
  exit 0
fi

EXPLICIT_SIGN_IDENTITY="$SIGN_IDENTITY"
if [ "$UNSIGNED" -eq 0 ]; then
  # Fail closed before running xcodebuild if signing identity is missing or rejected.
  SIGN_IDENTITY="$(resolve_signing_identity "$SIGN_IDENTITY" "$ALLOW_ADHOC" "$MISSING_CERT_HINT")"
fi

if [ -n "$NOTARIZE_PROFILE" ]; then
  if [ "$UNSIGNED" -eq 1 ]; then
    echo "ERROR: cannot notarize an --unsigned build" >&2
    exit 2
  fi
  if is_adhoc_identity "$SIGN_IDENTITY"; then
    echo "ERROR: cannot notarize an ad-hoc/self-signed build ('$SIGN_IDENTITY')" >&2
    exit 2
  fi
fi

[ -d "$PROJECT_PATH" ] || { echo "ERROR: Xcode project not found at $PROJECT_PATH" >&2; exit 1; }
[ -s "$ROOT_DIR/Packaging/AppIcon.icns" ] || { echo "ERROR: AppIcon.icns not found at $ROOT_DIR/Packaging/AppIcon.icns" >&2; exit 1; }
command -v xcodebuild >/dev/null 2>&1 || { echo "ERROR: xcodebuild not found on PATH" >&2; exit 1; }

DERIVED_DATA="$(mktemp -d "${TMPDIR:-/tmp}/owo-speak-xcode-XXXXXX")"
cleanup() {
  rm -rf "$DERIVED_DATA"
}
trap cleanup EXIT

XCODE_ARGS=(
  -project "$PROJECT_PATH"
  -scheme "$SCHEME"
  -configuration "$CONFIGURATION"
  -derivedDataPath "$DERIVED_DATA"
)

if [ "$UNSIGNED" -eq 0 ] && [ -n "$TEAM_ID" ] && ! is_adhoc_identity "$SIGN_IDENTITY"; then
  XCODE_ARGS+=("OWO_DEVELOPMENT_TEAM=$TEAM_ID" "DEVELOPMENT_TEAM=$TEAM_ID")
fi

if [ "$UNSIGNED" -eq 1 ] || is_adhoc_identity "$SIGN_IDENTITY"; then
  # For --allow-adhoc smoke builds, compile unsigned in xcodebuild and apply ad-hoc/self-signed codesign inside-out below.
  XCODE_ARGS+=(CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="")
elif [ -n "$EXPLICIT_SIGN_IDENTITY" ]; then
  XCODE_ARGS+=("CODE_SIGN_IDENTITY=$EXPLICIT_SIGN_IDENTITY")
fi

xcodebuild "${XCODE_ARGS[@]}" build

BUILT_APP="$DERIVED_DATA/Build/Products/$CONFIGURATION/OwO Speak.app"
[ -d "$BUILT_APP" ] || { echo "ERROR: built app bundle not found at $BUILT_APP" >&2; exit 1; }

# Resolve commit before creating $OUT_DIR so an unignored output path inside $ROOT_DIR never triggers false -dirty.
BUILD_COMMIT="$(resolve_build_commit)"

mkdir -p "$OUT_DIR"
DEST_APP="$OUT_DIR/OwO Speak.app"
rm -rf "$DEST_APP"
cp -R "$BUILT_APP" "$DEST_APP"

XPC_BUNDLE="$DEST_APP/Contents/XPCServices/dev.owo-workshop.owo-core-xpc.xpc"
SYSX_BUNDLE="$DEST_APP/Contents/Library/SystemExtensions/dev.owo-workshop.owo-speak.camera-extension.systemextension"

install -d -m 0755 "$DEST_APP/Contents/Resources"
install -m 0644 "$ROOT_DIR/Packaging/AppIcon.icns" "$DEST_APP/Contents/Resources/AppIcon.icns"

# Verify embedded bundle layout.
[ -x "$DEST_APP/Contents/MacOS/owo-speak" ] || { echo "ERROR: missing main executable $DEST_APP/Contents/MacOS/owo-speak" >&2; exit 1; }
[ -s "$DEST_APP/Contents/Resources/AppIcon.icns" ] || { echo "ERROR: missing AppIcon.icns in Resources" >&2; exit 1; }
[ -f "$DEST_APP/Contents/Resources/owo-component.json" ] || { echo "ERROR: missing owo-component.json in Resources" >&2; exit 1; }
[ -x "$XPC_BUNDLE/Contents/MacOS/owo-core-xpc" ] || { echo "ERROR: missing embedded XPC service at $XPC_BUNDLE" >&2; exit 1; }
[ -x "$SYSX_BUNDLE/Contents/MacOS/dev.owo-workshop.owo-speak.camera-extension" ] || { echo "ERROR: missing embedded Camera System Extension at $SYSX_BUNDLE" >&2; exit 1; }

if [ -n "$BUNDLE_VERSION" ]; then
  for plist in \
    "$DEST_APP/Contents/Info.plist" \
    "$XPC_BUNDLE/Contents/Info.plist" \
    "$SYSX_BUNDLE/Contents/Info.plist"; do
    plutil -replace CFBundleShortVersionString -string "$BUNDLE_VERSION" "$plist"
    plutil -replace CFBundleVersion -string "$BUNDLE_VERSION" "$plist"
    chmod 0644 "$plist"
  done
fi

if [ -n "$BUNDLE_BUILD_VERSION" ]; then
  for plist in \
    "$DEST_APP/Contents/Info.plist" \
    "$XPC_BUNDLE/Contents/Info.plist" \
    "$SYSX_BUNDLE/Contents/Info.plist"; do
    plutil -replace CFBundleVersion -string "$BUNDLE_BUILD_VERSION" "$plist"
    chmod 0644 "$plist"
  done
fi

plutil -replace OwoBuildCommit -string "$BUILD_COMMIT" "$DEST_APP/Contents/Info.plist"
chmod 0644 "$DEST_APP/Contents/Info.plist"

plutil -lint "$DEST_APP/Contents/Info.plist"
plutil -lint "$XPC_BUNDLE/Contents/Info.plist"
plutil -lint "$SYSX_BUNDLE/Contents/Info.plist"
# Match Xcode's camera extension template. Compile-only and ad-hoc smoke builds have no Apple signing team.
if [ "$UNSIGNED" -eq 0 ] && ! is_adhoc_identity "$SIGN_IDENTITY"; then
  extension_id=$(plutil -extract CFBundleIdentifier raw "$SYSX_BUNDLE/Contents/Info.plist")
  service=$(plutil -extract CMIOExtension.CMIOExtensionMachServiceName raw "$SYSX_BUNDLE/Contents/Info.plist")
  team=$(codesign -dv "$SYSX_BUNDLE" 2>&1 | sed -n 's/^TeamIdentifier=//p' || true)
  if [ -z "$team" ] || [ "$team" = "not set" ] || [ "$service" != "$team.$extension_id" ]; then
    echo "ERROR: camera extension Mach service must use the signing team and bundle identifier" >&2
    exit 1
  fi
fi
chmod -R go-w "$DEST_APP"
# Strip macOS provenance/Finder xattrs AFTER plutil edits so downstream codesign never sees detritus.
xattr -cr "$DEST_APP"

if [ "$UNSIGNED" -eq 0 ]; then
  RESOLVED_TEAM="$(resolve_team_id "$SIGN_IDENTITY" "$SYSX_BUNDLE")"

  XPC_ID="dev.owo-workshop.owo-core-xpc"
  SYSX_ID="dev.owo-workshop.owo-speak.camera-extension"
  APP_ID="dev.owo-workshop.owo-speak"

  build_codesign_args "$SIGN_IDENTITY" "$RESOLVED_TEAM" "$XPC_ID" "$USE_TIMESTAMP" ""
  XPC_ARGS=("${SIGN_ARGS[@]}")
  build_codesign_args "$SIGN_IDENTITY" "$RESOLVED_TEAM" "$SYSX_ID" "$USE_TIMESTAMP" ""
  SYSX_ARGS=("${SIGN_ARGS[@]}")
  build_codesign_args "$SIGN_IDENTITY" "$RESOLVED_TEAM" "$APP_ID" "$USE_TIMESTAMP" ""
  APP_ARGS=("${SIGN_ARGS[@]}")

  codesign "${XPC_ARGS[@]}" "$XPC_BUNDLE"
  codesign --verify --strict -v "$XPC_BUNDLE"
  verify_signed_bundle "$XPC_BUNDLE" "$SIGN_IDENTITY" "$XPC_ID" "$RESOLVED_TEAM"

  if codesign -d --entitlements - --xml "$SYSX_BUNDLE" 2>/dev/null | grep -q "<plist"; then
    codesign "${SYSX_ARGS[@]}" --preserve-metadata=entitlements "$SYSX_BUNDLE"
  else
    codesign "${SYSX_ARGS[@]}" --entitlements "$ROOT_DIR/Packaging/OwOSpeakCameraExtension.entitlements" "$SYSX_BUNDLE"
  fi
  codesign --verify --strict -v "$SYSX_BUNDLE"
  verify_signed_bundle "$SYSX_BUNDLE" "$SIGN_IDENTITY" "$SYSX_ID" "$RESOLVED_TEAM"

  if codesign -d --entitlements - --xml "$DEST_APP" 2>/dev/null | grep -q "<plist"; then
    codesign "${APP_ARGS[@]}" --preserve-metadata=entitlements "$DEST_APP"
  else
    codesign "${APP_ARGS[@]}" --entitlements "$ROOT_DIR/Packaging/OwOSpeak.entitlements" "$DEST_APP"
  fi
  codesign --verify --deep --strict -v "$DEST_APP"
  verify_signed_bundle "$DEST_APP" "$SIGN_IDENTITY" "$APP_ID" "$RESOLVED_TEAM"
fi

if [ "$RUN_LINT" -eq 1 ]; then
  if [ -z "$LINT_ENTITLEMENTS_PATH" ]; then
    LINT_ENTITLEMENTS_PATH="$ROOT_DIR/../homebrew-owo/scripts/lint-entitlements.sh"
    if [ ! -f "$LINT_ENTITLEMENTS_PATH" ] && [ -f "$ROOT_DIR/../homebrew-owo-v2/scripts/lint-entitlements.sh" ]; then
      LINT_ENTITLEMENTS_PATH="$ROOT_DIR/../homebrew-owo-v2/scripts/lint-entitlements.sh"
    fi
  fi
  [ -f "$LINT_ENTITLEMENTS_PATH" ] || { echo "ERROR: lint-entitlements.sh not found at $LINT_ENTITLEMENTS_PATH" >&2; exit 1; }
  bash "$LINT_ENTITLEMENTS_PATH" --artifacts "$OUT_DIR"
fi

if [ -n "$NOTARIZE_PROFILE" ]; then
  NOTARY_ZIP="$DERIVED_DATA/OwO-Speak-notarize.zip"
  ditto -c -k --keepParent "$DEST_APP" "$NOTARY_ZIP"
  xcrun notarytool submit "$NOTARY_ZIP" --keychain-profile "$NOTARIZE_PROFILE" --wait
  xcrun stapler staple "$DEST_APP"
  xcrun stapler validate "$DEST_APP"
fi

echo "Built release bundle: $DEST_APP"
