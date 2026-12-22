#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODESIGN_IDENTITY="${OWO_CODESIGN_IDENTITY:-${OWO_DEV_CERT:-}}"
TEAM_ID="${OWO_TEAM_ID:-${OWO_DEVELOPMENT_TEAM:-${APPLE_TEAM_ID:-}}}"
DEV_ENTITLEMENTS="$ROOT_DIR/Packaging/OwOSpeak-Dev.entitlements"
APP_IDENTIFIER="dev.owo-workshop.owo-speak"
XPC_IDENTIFIER="dev.owo-workshop.owo-core-xpc"
BUNDLE_VERSION=""
NO_SIGN=0
ALLOW_ADHOC=0
HARDENED_RUNTIME=0
PRINT_SIGNING_PLAN=0
POSITIONAL=()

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
    --allow-adhoc)
      ALLOW_ADHOC=1
      shift
      ;;
    --hardened-runtime)
      HARDENED_RUNTIME=1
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
      echo "ERROR: unknown flag '$1'. Usage: $0 [--version <VER>] [--no-sign] [--allow-adhoc] [--hardened-runtime] [--team-id <ID>] [--print-signing-plan] [BINARY_PATH [XPC_BINARY_PATH [OUT_DIR]]]" >&2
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

resolve_team_id() {
  local identity="$1"
  if [ -n "$TEAM_ID" ]; then
    printf '%s\n' "$TEAM_ID"
    return 0
  fi
  if [ "$identity" = "-" ]; then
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

build_unified_dr() {
  local bundle_id="$1"
  local team="$2"
  # Leading '=' tells codesign(1) this -r argument is a literal requirement, not a file path.
  printf '=designated => identifier "%s" and anchor apple generic and certificate leaf[subject.OU] = "%s" and ((certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[field.1.2.840.113635.100.6.1.13]) or (certificate 1[field.1.2.840.113635.100.6.2.1] and certificate leaf[field.1.2.840.113635.100.6.1.2]))' "$bundle_id" "$team"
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
  if [ "$HARDENED_RUNTIME" -eq 1 ] && [ "$identity" != "-" ]; then
    SIGN_ARGS+=(--options runtime --timestamp)
  elif [ "$HARDENED_RUNTIME" -eq 1 ]; then
    SIGN_ARGS+=(--options runtime)
  fi
  SIGN_ARGS+=(--identifier "$bundle_id")
  if [ -n "$entitlements_path" ]; then
    SIGN_ARGS+=(--entitlements "$entitlements_path")
  fi
  if [ -n "$team" ] && [ "$identity" != "-" ]; then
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

  build_signing_args "$RESOLVED_ID" "$RESOLVED_TEAM" "$APP_IDENTIFIER" "$DEV_ENTITLEMENTS"
  codesign "${SIGN_ARGS[@]}" "$BUNDLE_DIR"

  codesign --verify --deep --strict "$BUNDLE_DIR"
fi

echo "Assembled $BUNDLE_DIR"
