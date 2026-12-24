#!/usr/bin/env bash
# Shared Apple Team ID resolution, signing policy, and DR/Hardened Runtime verification helpers
# sourced by scripts/bundle-app.sh and scripts/build-release-app.sh.

is_sha1_hex() {
  [[ "$1" =~ ^[0-9A-Fa-f]{40}$ ]]
}

validate_team_id() {
  local candidate="$1"
  if [[ ! "$candidate" =~ ^[A-Z0-9]{10}$ ]]; then
    echo "ERROR: invalid Apple Team ID '$candidate' (expected 10 uppercase alphanumeric characters)" >&2
    return 2
  fi
}

# Looks up SHA-1 (mode=sha_by_cn, uses -v) or CN (mode=cn_by_sha, omits -v so untrusted self-signed certs match).
lookup_identity_field() {
  local mode="$1"
  local want="$2"
  local -a cmd=(security find-identity)
  if [ "$mode" = "sha_by_cn" ]; then
    cmd+=(-v)
  fi
  cmd+=(-p codesigning)
  "${cmd[@]}" 2>/dev/null | awk -v mode="$mode" -v want="$want" '
    {
      if (match($0, /[0-9A-Fa-f]{40}[[:space:]]+"[^"]+"/)) {
        chunk = substr($0, RSTART, RLENGTH)
        sha = substr(chunk, 1, 40)
        qstart = index(chunk, "\"")
        cn = substr(chunk, qstart + 1, length(chunk) - qstart - 1)
        if (!found && mode == "sha_by_cn" && cn == want) {
          out = sha; found = 1
        } else if (!found && mode == "cn_by_sha" && toupper(sha) == toupper(want)) {
          out = cn; found = 1
        }
      }
    }
    END { if (found) print out }
  ' || true
}

resolve_valid_identity_sha1() {
  lookup_identity_field "sha_by_cn" "$1"
}

resolve_identity_cn_by_sha1() {
  lookup_identity_field "cn_by_sha" "$1"
}

is_adhoc_identity() {
  local identity="${1:-}"
  case "$identity" in
    "-"|"OwO Dev") return 0 ;;
  esac
  if is_sha1_hex "$identity" && command -v security >/dev/null 2>&1; then
    local resolved_cn
    resolved_cn="$(resolve_identity_cn_by_sha1 "$identity")"
    case "$resolved_cn" in
      "-"|"OwO Dev") return 0 ;;
    esac
  fi
  return 1
}

# Use Apple TSA --timestamp only for Developer ID Application* certs or explicit --timestamp;
# Apple Development and local certs default to --timestamp=none to avoid offline TSA hangs.
should_use_timestamp() {
  local identity="$1"
  local explicit_timestamp="${2:-0}"
  if [ "$explicit_timestamp" -eq 1 ]; then
    return 0
  fi
  local cn="$identity"
  if is_sha1_hex "$identity" && command -v security >/dev/null 2>&1; then
    local resolved_cn
    resolved_cn="$(resolve_identity_cn_by_sha1 "$identity")"
    if [ -n "$resolved_cn" ]; then
      cn="$resolved_cn"
    fi
  fi
  case "$cn" in
    "Developer ID Application"|"Developer ID Application:"*) return 0 ;;
    *) return 1 ;;
  esac
}

resolve_signing_identity() {
  local explicit_id="$1"
  local allow_adhoc="$2"
  local missing_hint="$3"
  if [ -n "$explicit_id" ]; then
    if is_adhoc_identity "$explicit_id" && [ "$allow_adhoc" -ne 1 ]; then
      echo "ERROR: signing identity '$explicit_id' is ad-hoc/self-signed and rejected unless --allow-adhoc is passed explicitly." >&2
      return 1
    fi
    printf '%s\n' "$explicit_id"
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
  if [ "$allow_adhoc" -eq 1 ]; then
    printf '%s\n' "-"
    return 0
  fi
  echo "ERROR: No Developer ID Application or Apple Development signing identity found. $missing_hint" >&2
  return 1
}

build_unified_dr() {
  local bundle_id="$1"
  local team="$2"
  # Leading '=' tells codesign(1) this -r argument is a literal requirement, not a file path.
  printf '=designated => identifier "%s" and anchor apple generic and certificate leaf[subject.OU] = "%s" and ((certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[field.1.2.840.113635.100.6.1.13]) or (certificate 1[field.1.2.840.113635.100.6.2.1] and certificate leaf[field.1.2.840.113635.100.6.1.2]))' "$bundle_id" "$team"
}

# Populates SIGN_ARGS with the exact codesign argument vector used by --print-signing-plan and live signing.
build_codesign_args() {
  local identity="$1"
  local team="$2"
  local bundle_id="$3"
  local use_timestamp="$4"
  local entitlements_path="${5:-}"

  # macOS 15.7 codesign(1) requires --sign BEFORE --options runtime.
  SIGN_ARGS=(--force --sign "$identity" --options runtime)
  if [ "$identity" != "-" ]; then
    if should_use_timestamp "$identity" "$use_timestamp"; then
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
    validate_team_id "$team" || return 2
    SIGN_ARGS+=(-r "$(build_unified_dr "$bundle_id" "$team")")
  fi
}

find_certificate_pem_by_sha1() {
  local sha_upper
  sha_upper="$(printf '%s' "$1" | tr '[:lower:]' '[:upper:]')"
  security find-certificate -Z -a -p 2>/dev/null | awk -v sha="$sha_upper" '
    /SHA-1 hash:/ { match_sha = (!done && index(toupper($0), sha) > 0) }
    match_sha && /-----BEGIN CERTIFICATE-----/ { in_pem = 1 }
    in_pem { print }
    in_pem && /-----END CERTIFICATE-----/ { in_pem = 0; match_sha = 0; done = 1 }
  ' || true
}

extract_subject_ou_from_pem() {
  local pem="$1"
  printf '%s\n' "$pem" | openssl x509 -noout -subject -nameopt RFC2253,sep_multiline 2>/dev/null | awk '
    /^[[:space:]]*OU=[A-Z0-9]{10}[[:space:]]*$/ {
      sub(/^[[:space:]]*OU=/, "")
      sub(/[[:space:]]*$/, "")
      if (!found) {
        out = $0
        found = 1
      }
    }
    END { if (found) print out }
  ' || true
}

# Precedence: explicit TEAM_ID -> Keychain cert subject.OU (SHA-1 or valid identity SHA-1 or CN) ->
# optional signed sysx bundle TeamIdentifier -> Developer ID Application CN suffix fallback.
# Fails closed for empty or unresolved non-ad-hoc signing identities.
resolve_team_id() {
  local identity="${1:-}"
  local sysx_bundle="${2:-}"
  if [ -z "$identity" ]; then
    echo "ERROR: cannot resolve Apple Team ID for empty signing identity" >&2
    return 1
  fi
  if is_adhoc_identity "$identity"; then
    return 0
  fi
  if [ -n "${TEAM_ID:-}" ]; then
    validate_team_id "$TEAM_ID" || return 2
    printf '%s\n' "$TEAM_ID"
    return 0
  fi
  if command -v security >/dev/null 2>&1 && command -v openssl >/dev/null 2>&1; then
    local lookup_sha="" pem="" ou=""
    if is_sha1_hex "$identity"; then
      lookup_sha="$identity"
    else
      lookup_sha="$(resolve_valid_identity_sha1 "$identity")"
    fi
    if [ -n "$lookup_sha" ]; then
      pem="$(find_certificate_pem_by_sha1 "$lookup_sha")"
    fi
    if [ -z "$pem" ] && ! is_sha1_hex "$identity"; then
      pem="$(security find-certificate -c "$identity" -p 2>/dev/null || true)"
    fi
    if [ -n "$pem" ]; then
      ou="$(extract_subject_ou_from_pem "$pem")"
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
      from_name="$(printf '%s\n' "$identity" | sed -n 's/.*(\([A-Z0-9]\{10\}\))[[:space:]]*$/\1/p' | head -n 1 || true)"
      if [ -n "$from_name" ]; then
        printf '%s\n' "$from_name"
        return 0
      fi
      ;;
  esac
  echo "ERROR: failed to resolve Apple Team ID (subject.OU) for signing identity '$identity'. Pass --team-id <10-char-ID> or set OWO_TEAM_ID." >&2
  return 1
}

# Verifies that a signed bundle's Designated Requirement binds identifier, Apple generic anchor,
# Team ID (quoted or unquoted, because macOS csreq quotes digit-leading Team IDs and omits quotes
# on letter-leading Team IDs), all 4 Dev/Prod Apple OIDs, and never pins cdhash.
verify_dr_text() {
  local dr_out="$1"
  local expected_id="$2"
  local expected_team="$3"
  validate_team_id "$expected_team" || return 2
  local dr_line
  dr_line="$(printf '%s\n' "$dr_out" | grep -E -- '^designated => ' | head -n 1 || true)"
  if [ -z "$dr_line" ] \
    || ! printf '%s\n' "$dr_line" | grep -Fq -- "identifier \"$expected_id\"" \
    || ! printf '%s\n' "$dr_line" | grep -Fq -- "anchor apple generic" \
    || ! printf '%s\n' "$dr_line" | grep -Eq -- "certificate leaf\[subject\.OU\] = \"?${expected_team}\"?([[:space:]);]|$)" \
    || ! printf '%s\n' "$dr_line" | grep -Fq -- "certificate 1[field.1.2.840.113635.100.6.2.6]" \
    || ! printf '%s\n' "$dr_line" | grep -Fq -- "certificate leaf[field.1.2.840.113635.100.6.1.13]" \
    || ! printf '%s\n' "$dr_line" | grep -Fq -- "certificate 1[field.1.2.840.113635.100.6.2.1]" \
    || ! printf '%s\n' "$dr_line" | grep -Fq -- "certificate leaf[field.1.2.840.113635.100.6.1.2]" \
    || printf '%s\n' "$dr_line" | grep -Eiq -- 'cdhash'; then
    echo "ERROR: Designated Requirement verification failed (expected id='$expected_id', OU='$expected_team', 4 Dev/Prod OIDs, zero cdhash): $dr_out" >&2
    return 1
  fi
}

verify_signed_bundle_hr() {
  local bundle_path="$1"
  local dv_out
  if ! dv_out="$(codesign -dv "$bundle_path" 2>&1)"; then
    echo "ERROR: codesign -dv failed for $bundle_path: $dv_out" >&2
    return 1
  fi
  if ! printf '%s\n' "$dv_out" | grep -Eq -- '^CodeDirectory[[:space:]].*flags=0x[0-9a-fA-F]+\(([^)]*,)?runtime(,[^)]*)?\)'; then
    echo "ERROR: Hardened Runtime (runtime) flag missing from codesign metadata: $dv_out" >&2
    return 1
  fi
}

verify_signed_bundle_dr() {
  local bundle_path="$1"
  local expected_id="$2"
  local expected_team="$3"
  local dr_out
  if ! dr_out="$(codesign -d -r - "$bundle_path" 2>&1)"; then
    echo "ERROR: codesign -d -r - failed for $bundle_path: $dr_out" >&2
    return 1
  fi
  verify_dr_text "$dr_out" "$expected_id" "$expected_team" || return $?
  verify_signed_bundle_hr "$bundle_path"
}

verify_signed_bundle() {
  local bundle_path="$1"
  local identity="$2"
  local expected_id="$3"
  local expected_team="$4"
  if ! is_adhoc_identity "$identity"; then
    verify_signed_bundle_dr "$bundle_path" "$expected_id" "$expected_team"
  else
    verify_signed_bundle_hr "$bundle_path"
  fi
}
