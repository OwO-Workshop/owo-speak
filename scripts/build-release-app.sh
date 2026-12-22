#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_PATH="$ROOT_DIR/Xcode/OwOSpeak.xcodeproj"
SCHEME="OwO Speak"
CONFIGURATION="Release"

UNSIGNED=0
OUT_DIR="$ROOT_DIR/.build/xcode-release"
DERIVED_DATA=""
BUNDLE_VERSION="${OWO_RELEASE_VERSION:-}"
TEAM_ID="${OWO_TEAM_ID:-${OWO_DEVELOPMENT_TEAM:-${APPLE_TEAM_ID:-}}}"
SIGN_IDENTITY="${OWO_CODESIGN_IDENTITY:-${OWO_DEV_CERT:-}}"
NOTARIZE_PROFILE="${OWO_NOTARIZE_PROFILE:-}"
LINT_ENTITLEMENTS_PATH=""
RUN_LINT=0
PRINT_SIGNING_PLAN=0

is_sha1_hex() {
  [[ "$1" =~ ^[0-9A-Fa-f]{40}$ ]]
}

validate_team_id() {
  local candidate="$1"
  if [[ ! "$candidate" =~ ^[A-Z0-9]{10}$ ]]; then
    echo "ERROR: invalid Apple Team ID '$candidate' (expected 10 uppercase alphanumeric characters)" >&2
    exit 2
  fi
}

resolve_release_identity() {
  if [ -n "$SIGN_IDENTITY" ]; then
    printf '%s\n' "$SIGN_IDENTITY"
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
  return 0
}

build_unified_dr() {
  local bundle_id="$1"
  local team="$2"
  # Leading '=' tells codesign(1) this -r argument is a literal requirement, not a file path.
  printf '=designated => identifier "%s" and anchor apple generic and certificate leaf[subject.OU] = "%s" and ((certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[field.1.2.840.113635.100.6.1.13]) or (certificate 1[field.1.2.840.113635.100.6.2.1] and certificate leaf[field.1.2.840.113635.100.6.1.2]))' "$bundle_id" "$team"
}

resolve_team_id() {
  local identity="$1"
  local sysx_bundle="${2:-}"
  if [ -n "$TEAM_ID" ]; then
    printf '%s\n' "$TEAM_ID"
    return 0
  fi
  if [ -z "$identity" ] || [ "$identity" = "-" ]; then
    return 0
  fi
  if command -v security >/dev/null 2>&1 && command -v openssl >/dev/null 2>&1; then
    local pem="" subject="" ou=""
    if is_sha1_hex "$identity"; then
      pem="$(security find-certificate -Z -a -p 2>/dev/null | awk -v sha="$(printf '%s' "$identity" | tr '[:lower:]' '[:upper:]')" '
        /SHA-1 hash:/ { match_sha = (!done && toupper($0) ~ sha) }
        match_sha && /-----BEGIN CERTIFICATE-----/ { in_pem = 1 }
        in_pem { print }
        in_pem && /-----END CERTIFICATE-----/ { in_pem = 0; match_sha = 0; done = 1 }
      ' || true)"
    else
      pem="$(security find-certificate -c "$identity" -p 2>/dev/null || true)"
    fi
    if [ -n "$pem" ]; then
      subject="$(printf '%s\n' "$pem" | openssl x509 -noout -subject -nameopt RFC2253 2>/dev/null | sed 's/^subject=[[:space:]]*//' || true)"
      ou="$(printf '%s\n' "$subject" | tr ',' '\n' | sed -n 's/^[[:space:]]*OU=\([A-Z0-9]\{10\}\)[[:space:]]*$/\1/p' | head -n 1)"
      if [ -n "$ou" ]; then
        printf '%s\n' "$ou"
        return 0
      fi
    fi
  fi
  if [ -n "$sysx_bundle" ] && [ -d "$sysx_bundle" ]; then
    local from_bundle
    from_bundle="$(codesign -dv "$sysx_bundle" 2>&1 | sed -n 's/^TeamIdentifier=//p' | head -n 1 || true)"
    if [ -n "$from_bundle" ] && [ "$from_bundle" != "not set" ]; then
      printf '%s\n' "$from_bundle"
      return 0
    fi
  fi
  # Only Developer ID Application CNs embed subject.OU in parentheses; Apple Development CNs embed personal user IDs.
  case "$identity" in
    "Developer ID Application:"*)
      local from_name
      from_name="$(printf '%s\n' "$identity" | sed -n 's/.*(\([A-Z0-9]\{10\}\)).*/\1/p' | head -n 1)"
      if [ -n "$from_name" ]; then
        printf '%s\n' "$from_name"
        return 0
      fi
      ;;
  esac
  return 0
}

# Populates CODESIGN_BASE and builds target signing arguments for both --print-signing-plan and live signing.
init_codesign_base() {
  # macOS 15.7 codesign(1) requires --sign BEFORE --options runtime.
  if [ "$SIGN_IDENTITY" = "-" ]; then
    CODESIGN_BASE=(--force --sign "$SIGN_IDENTITY" --options runtime)
  else
    CODESIGN_BASE=(--force --sign "$SIGN_IDENTITY" --options runtime --timestamp)
  fi
}

build_target_signing_args() {
  local bundle_id="$1"
  local team="$2"
  TARGET_SIGN_ARGS=("${CODESIGN_BASE[@]}" --identifier "$bundle_id")
  if [ -n "$team" ] && [ "$SIGN_IDENTITY" != "-" ]; then
    validate_team_id "$team"
    TARGET_SIGN_ARGS+=(-r "$(build_unified_dr "$bundle_id" "$team")")
  fi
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

usage() {
  cat <<'EOF'
Usage: scripts/build-release-app.sh [OPTIONS]

Builds OwO Speak.app (with embedded owo-core-xpc.xpc and OwO Speak Camera Extension .systemextension)
via Xcode/OwOSpeak.xcodeproj.

Options:
  --unsigned                      Build without code signing (CI / local compile verification)
  --out <dir>                     Output directory for OwO Speak.app (default: .build/xcode-release)
  --version <ver>                 Set CFBundleShortVersionString and CFBundleVersion across bundles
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
    --out)
      [ "$#" -ge 2 ] || { echo "ERROR: --out requires a directory" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --version)
      [ "$#" -ge 2 ] || { echo "ERROR: --version requires a version string" >&2; exit 2; }
      BUNDLE_VERSION="$2"
      shift 2
      ;;
    --team-id)
      [ "$#" -ge 2 ] || { echo "ERROR: --team-id requires a Team ID" >&2; exit 2; }
      TEAM_ID="$2"
      shift 2
      ;;
    --sign-identity)
      [ "$#" -ge 2 ] || { echo "ERROR: --sign-identity requires a signing identity" >&2; exit 2; }
      SIGN_IDENTITY="$2"
      shift 2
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
  if [ -z "$SIGN_IDENTITY" ]; then
    SIGN_IDENTITY="$(resolve_release_identity)"
  fi
  if [ -z "$SIGN_IDENTITY" ]; then
    echo "ERROR: No Developer ID Application or Apple Development signing identity found. Set OWO_CODESIGN_IDENTITY or pass --sign-identity." >&2
    exit 1
  fi
  RESOLVED_TEAM="$(resolve_team_id "$SIGN_IDENTITY")"
  init_codesign_base
  build_target_signing_args "dev.owo-workshop.owo-speak" "$RESOLVED_TEAM"
  printf 'codesign'
  for arg in "${TARGET_SIGN_ARGS[@]}"; do
    printf ' %s' "$arg"
  done
  printf '\n'
  exit 0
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

if [ -n "$TEAM_ID" ]; then
  XCODE_ARGS+=("OWO_DEVELOPMENT_TEAM=$TEAM_ID" "DEVELOPMENT_TEAM=$TEAM_ID")
fi

if [ "$UNSIGNED" -eq 1 ]; then
  XCODE_ARGS+=(CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="")
elif [ -n "$SIGN_IDENTITY" ]; then
  XCODE_ARGS+=("CODE_SIGN_IDENTITY=$SIGN_IDENTITY")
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

plutil -replace OwoBuildCommit -string "$BUILD_COMMIT" "$DEST_APP/Contents/Info.plist"
chmod 0644 "$DEST_APP/Contents/Info.plist"

plutil -lint "$DEST_APP/Contents/Info.plist"
plutil -lint "$XPC_BUNDLE/Contents/Info.plist"
plutil -lint "$SYSX_BUNDLE/Contents/Info.plist"
# Match Xcode's camera extension template. Compile-only builds have no signing team.
if [ "$UNSIGNED" -eq 0 ]; then
  extension_id=$(plutil -extract CFBundleIdentifier raw "$SYSX_BUNDLE/Contents/Info.plist")
  service=$(plutil -extract CMIOExtension.CMIOExtensionMachServiceName raw "$SYSX_BUNDLE/Contents/Info.plist")
  team=$(codesign -dv "$SYSX_BUNDLE" 2>&1 | sed -n 's/^TeamIdentifier=//p')
  if [ -z "$team" ] || [ "$team" = "not set" ] || [ "$service" != "$team.$extension_id" ]; then
    echo "ERROR: camera extension Mach service must use the signing team and bundle identifier" >&2
    exit 1
  fi
fi
chmod -R go-w "$DEST_APP"
# Strip macOS provenance/Finder xattrs AFTER plutil edits so downstream codesign never sees detritus.
xattr -cr "$DEST_APP"

if [ "$UNSIGNED" -eq 0 ] && [ -z "$SIGN_IDENTITY" ]; then
  SIGN_IDENTITY="$(resolve_release_identity)"
fi

if [ "$UNSIGNED" -eq 0 ] && [ -n "$SIGN_IDENTITY" ]; then
  RESOLVED_TEAM="$(resolve_team_id "$SIGN_IDENTITY" "$SYSX_BUNDLE")"

  init_codesign_base
  XPC_ID="dev.owo-workshop.owo-core-xpc"
  SYSX_ID="dev.owo-workshop.owo-speak.camera-extension"
  APP_ID="dev.owo-workshop.owo-speak"

  build_target_signing_args "$XPC_ID" "$RESOLVED_TEAM"
  XPC_ARGS=("${TARGET_SIGN_ARGS[@]}")
  build_target_signing_args "$SYSX_ID" "$RESOLVED_TEAM"
  SYSX_ARGS=("${TARGET_SIGN_ARGS[@]}")
  build_target_signing_args "$APP_ID" "$RESOLVED_TEAM"
  APP_ARGS=("${TARGET_SIGN_ARGS[@]}")

  codesign "${XPC_ARGS[@]}" "$XPC_BUNDLE"
  codesign --verify --strict "$XPC_BUNDLE"

  if codesign -d --entitlements - --xml "$SYSX_BUNDLE" 2>/dev/null | grep -q "<plist"; then
    codesign "${SYSX_ARGS[@]}" --preserve-metadata=entitlements "$SYSX_BUNDLE"
  else
    codesign "${SYSX_ARGS[@]}" --entitlements "$ROOT_DIR/Packaging/OwOSpeakCameraExtension.entitlements" "$SYSX_BUNDLE"
  fi
  codesign --verify --strict "$SYSX_BUNDLE"

  if codesign -d --entitlements - --xml "$DEST_APP" 2>/dev/null | grep -q "<plist"; then
    codesign "${APP_ARGS[@]}" --preserve-metadata=entitlements "$DEST_APP"
  else
    codesign "${APP_ARGS[@]}" --entitlements "$ROOT_DIR/Packaging/OwOSpeak.entitlements" "$DEST_APP"
  fi
  codesign --verify --deep --strict "$DEST_APP"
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
  [ "$UNSIGNED" -eq 0 ] || { echo "ERROR: cannot notarize an --unsigned build" >&2; exit 2; }
  NOTARY_ZIP="$DERIVED_DATA/OwO-Speak-notarize.zip"
  ditto -c -k --keepParent "$DEST_APP" "$NOTARY_ZIP"
  xcrun notarytool submit "$NOTARY_ZIP" --keychain-profile "$NOTARIZE_PROFILE" --wait
  xcrun stapler staple "$DEST_APP"
  xcrun stapler validate "$DEST_APP"
fi

echo "Built release bundle: $DEST_APP"
