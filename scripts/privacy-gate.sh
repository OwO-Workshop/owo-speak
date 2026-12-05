#!/bin/bash
# ADR-0002 privacy leak gate. Scans tracked files; `--self-test` proves every pattern fires.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Optional whitespace between split octets and their commas.
WS='[[:space:]]*'
# Second octet of RFC 6598 100.64/10 (64-127), the tailnet range.
CGNAT_2ND='(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])'
# Leaks written out whole: home and volume paths, key armor, token prefixes, Tailscale IPv6 and MagicDNS.
VERBATIM='/Users/[a-zA-Z0-9._-]+/|/Volumes/[a-zA-Z0-9._-]+/|BEGIN .* PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|sk-ant-[A-Za-z0-9]{10,}|sk-proj-[A-Za-z0-9]{10,}|fd7a:115c:a1e0:|\.ts\.net([^a-zA-Z0-9]|$)'
# Any dotted 100.x.y.z, not only CGNAT: version-looking tailnet addresses slipped through before.
DOTTED_100='(^|[^0-9.])100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}([^0-9]|$)'
# An IPv4 rebuilt from four integer literals in a "{}.{}.{}.{}" format string.
# One split octet: an integer literal, maybe `u8`-suffixed or quoted.
OCTET='"?[0-9]+(_?u8)?"?'
SPLIT_FMT="\\{\\}\\.\\{\\}\\.\\{\\}\\.\\{\\}\"${WS},${WS}${OCTET}${WS},${WS}${OCTET}${WS},${WS}${OCTET}${WS},${WS}${OCTET}"
# Four comma-separated CGNAT octets: arrays, Ipv4Addr::new(..), split args.
SPLIT_OCTETS="(^|[^0-9.])100(_?u8)?${WS},${WS}${CGNAT_2ND}${WS},${WS}[0-9]+${WS},${WS}[0-9]+"
# git grep reports a match inside a binary file as one "Binary file ... matches" line; that fails closed.
PATTERN="${VERBATIM}|${DOTTED_100}|${SPLIT_FMT}|${SPLIT_OCTETS}|^Binary file .* matches$"
# Exact-token fixtures: RFC 6598 test address and the non-CGNAT negative case in feedback_cli tests.
ALLOWED_100='100\.64\.0\.1|100\.10\.2\.3'

# Prints each stdin line that still matches PATTERN once allowlisted tokens are masked.
# Fails on a sed or grep error, so a broken scan can't pass as clean.
# shortcut: single-line patterns only, a format!/array split across lines by rustfmt slips through; upgrade to a token scanner if that ever lands.
scan() {
  # Applied twice: the trailing separator is consumed, so back-to-back allowed tokens need a second pass.
  local allow="s/(^|[^0-9.])(${ALLOWED_100})([^0-9]|\$)/\\1allowed-ip\\3/g"
  sed -E -e "$allow" -e "$allow" | { grep -E "$PATTERN" || [ "$?" -eq 1 ]; }
}

if [ "${1:-}" = "--self-test" ]; then
  must_flag=(
    'let ip = format!("{}.{}.{}.{}", 100, 65, 4, 3);'
    'let ip = format!("{}.{}.{}.{}",192,0,2,7);'
    'const HOST: [u8; 4] = [100, 65, 4, 3];'
    'Ipv4Addr::new(100, 127, 0, 9)'
    'const HOST: [u8; 4] = [100_u8, 65, 4, 3];'
    'format!("{}.{}.{}.{}", "100", "65", "4", "3")'
    'host fd7a:115c:a1e0::1'
    'ssh box.tail1234.ts.net'
    'Binary file bundle/x.icns matches'
    'ssh me@100.65.4.3'
    'reach 100.5.6.7 now'
    'allowed 100.64.0.1 next to 100.65.4.3'
    'let v = "100.64.0.10";'
    'cd /Users/someone/x'
    'ls /Volumes/Drive/x'
  )
  must_pass=(
    'let ip = "100.64.0.1";'
    'assert!(!scan("version 100.10.2.3"));'
    'let rgba = [100, 20, 30, 255];'
    'let ip = "192.0.2.7";'
    'a 100.64.0.1 100.64.0.1 b'
  )
  failed=0
  for sample in "${must_flag[@]}"; do
    [ -n "$(printf '%s\n' "$sample" | scan)" ] || { echo "SELF-TEST MISS: $sample" >&2; failed=1; }
  done
  for sample in "${must_pass[@]}"; do
    [ -z "$(printf '%s\n' "$sample" | scan)" ] || { echo "SELF-TEST FALSE POSITIVE: $sample" >&2; failed=1; }
  done
  [ "$failed" -eq 0 ] || exit 1
  echo "privacy gate self-test passed"
  exit 0
fi

# git grep exits 1 on no match (clean tree); any other failure still fails closed.
hits="$({ git grep -nE "$PATTERN" -- ':!scripts/privacy-gate.sh' ':!.owo-spec/**' ':!docs/research/**' || [ "$?" -eq 1 ]; } | scan)"
if [ -n "$hits" ]; then
  printf '%s\n' "$hits"
  echo "ERROR: ADR-0002 privacy leak detected!" >&2
  exit 1
fi
