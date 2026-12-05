#!/bin/bash
# ADR-0002 privacy leak gate. Scans tracked files; `--self-test` proves every pattern fires.
set -euo pipefail

# Repo root; git grep's pathspecs and tracked-file list are relative to it.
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
# One format placeholder: Rust `{}`/`{a}`, shell `$a`/`${a}`, printf `%d`, Swift `\(a)`.
PH='(\{[^{}"]*\}|\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|%[0-9]*[du]|\\\([^()]*\))'
# A format string that rebuilds an IPv4 from four placeholders, whatever its args. Real code
# formats addresses through Ipv4Addr, so the shape alone is the leak.
DOTTED_FMT="${PH}\\.${PH}\\.${PH}\\.${PH}"
# An IPv4 in 100.64/10 packed into a u32 hex literal (0x64400000-0x647fffff), `_` separators allowed.
HEX_CGNAT='(^|[^0-9a-zA-Z_])0[xX]6_?4_?[4-7](_?[0-9a-fA-F]){5}([^0-9a-fA-F]|$)'
# The same range as a decimal u32 (1681915904-1686110207); scan strips digit `_` separators first.
# Unix timestamps from Apr-Jun 2023 fall in this range, so expect the odd false positive.
DEC_CGNAT='(^|[^0-9a-zA-Z_.])(168191590[4-9]|16819159[1-9][0-9]|168191[6-9][0-9]{3}|16819[2-9][0-9]{4}|168[2-5][0-9]{6}|16860[0-9]{5}|168610[0-9]{4}|1686110[01][0-9]{2}|168611020[0-7])([^0-9]|$)'
# A first octet of 100 shifted into a packed u32, with up to ten chars of suffix or cast between.
SHIFT_100="(^|[^0-9a-zA-Z_.])100[a-z0-9_ )]{0,10}<<${WS}24([^0-9]|\$)"
# One split octet's tail: an optional `u8` suffix and closing quote.
SFX='(_?u8)?"?'
# Four comma-separated CGNAT octets: arrays, Ipv4Addr::new(..), split args.
SPLIT_OCTETS="(^|[^0-9.])\"?100${SFX}${WS},${WS}\"?${CGNAT_2ND}${SFX}${WS},${WS}\"?[0-9]+${SFX}${WS},${WS}\"?[0-9]+"
# Every leak shape as one ERE: git grep's prefilter and scan's matcher. git grep reports a match
# inside a binary file as one "Binary file ... matches" line; that fails closed.
PATTERN="${VERBATIM}|${DOTTED_100}|${DOTTED_FMT}|${HEX_CGNAT}|${DEC_CGNAT}|${SHIFT_100}|${SPLIT_OCTETS}|^Binary file .* matches$"
# Exact-token fixtures: RFC 6598 test address and the non-CGNAT negative case in feedback_cli tests.
ALLOWED_100='100\.64\.0\.1|100\.10\.2\.3'

# Prints each stdin line that still matches PATTERN once allowlisted tokens are masked and `_`
# separators between digits dropped. Fails on a sed or grep error, so a broken scan can't pass as clean.
scan() {
  # Each applied twice: a match eats its trailing char, so adjacent allowed tokens or `1_2_3` need two.
  local allow="s/(^|[^0-9.])(${ALLOWED_100})([^0-9]|\$)/\\1allowed-ip\\3/g"
  local digit_sep='s/([0-9])_([0-9])/\1\2/g'
  sed -E -e "$allow" -e "$allow" -e "$digit_sep" -e "$digit_sep" | { grep -E "$PATTERN" || [ "$?" -eq 1 ]; }
}

# Perl (-0777 -n) program printing each input file as one `<file>:<text>` line with `//` comments
# dropped and every line break collapsed to a space, so octets rustfmt split across lines line up
# for scan. Any warning (an unreadable file) dies, so no file is skipped silently. The second pass
# of the real scan runs it over every text file and reports only the file name.
FLATTEN='BEGIN { $SIG{__WARN__} = sub { die @_ } } s{//[^\n]*}{}g; s/\s*\n\s*/ /g; print "$ARGV:$_\n"'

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
    $'let ip = format!(\n    "{}.{}.{}.{}",\n    100,\n    65,\n    4,\n    3\n);'
    $'const HOST: [u8; 4] = [\n    100,\n    65,\n    4,\n    3,\n];'
    'let ip = format!("{a}.{b}.{c}.{d}");'
    'format!("{a}.{b}.{c}.{d}", a = 100, b = 65, c = 4, d = 3)'
    'format!("{}.{}.{}.{}", a, b, c, d)'
    'Ipv4Addr::from(0x6441_0403)'
    'let n: u32 = 0x64410403;'
    'Ipv4Addr::from(1681978371_u32)'
    'let n = (100 << 24) | (65 << 16) | (4 << 8) | 3;'
    'let n = ((100 as u32) << 24) | 3;'
    'let n = 1_681_978_371_u32;'
    'const HOST: [u8; 4] = [100u8, 65u8, 4u8, 3u8];'
    '["100", "65", "4", "3"]'
    $'Ipv4Addr::new(\n    100, // a\n    65,  // b\n    4,\n    3,\n)'
    'ip="$a.$b.$c.$d"'
    'ip="${a}.${b}.${c}.${d}"'
    "printf '%d.%d.%d.%d' 100 65 4 3"
    'let ip = "\(a).\(b).\(c).\(d)"'
  )
  must_pass=(
    'let ip = "100.64.0.1";'
    'assert!(!scan("version 100.10.2.3"));'
    'let rgba = [100, 20, 30, 255];'
    'let ip = "192.0.2.7";'
    'a 100.64.0.1 100.64.0.1 b'
    $'let rgba = [\n    100,\n    20,\n    30,\n    255,\n];'
    'let v = format!("{}.{}.{}", major, minor, patch);'
    'let ts = [1681915903, 1686110208];'
    'let mask = 0x6480_0000;'
    'let x = 1_u32 << 24;'
    'echo "$version.$build"'
    'let price = 1_000_000;'
  )
  failed=0
  for sample in "${must_flag[@]}"; do
    [ -n "$(printf '%s\n' "$sample" | scan)$(printf '%s\n' "$sample" | perl -0777 -ne "$FLATTEN" | scan)" ] || { echo "SELF-TEST MISS: $sample" >&2; failed=1; }
  done
  for sample in "${must_pass[@]}"; do
    [ -z "$(printf '%s\n' "$sample" | scan)$(printf '%s\n' "$sample" | perl -0777 -ne "$FLATTEN" | scan)" ] || { echo "SELF-TEST FALSE POSITIVE: $sample" >&2; failed=1; }
  done
  [ "$failed" -eq 0 ] || exit 1
  echo "privacy gate self-test passed"
  exit 0
fi

# Pathspecs excluded from both passes: this script's own samples, the synced spec, research notes.
SCOPE=(':!scripts/privacy-gate.sh' ':!.owo-spec/**' ':!docs/research/**')
# git grep exits 1 on no match (clean tree); any other failure still fails closed.
hits="$({ git grep -nE "$PATTERN" -- "${SCOPE[@]}" || [ "$?" -eq 1 ]; } | scan)"
split_hits="$({ git grep -Ilz '^' -- "${SCOPE[@]}" || [ "$?" -eq 1 ]; } | xargs -0 perl -0777 -ne "$FLATTEN" | scan | cut -d: -f1 | sed 's/$/: leak (flattened-file scan, line breaks ignored)/')"
hits="$(printf '%s\n%s' "$hits" "$split_hits" | sed '/^$/d')"
if [ -n "$hits" ]; then
  printf '%s\n' "$hits"
  echo "ERROR: ADR-0002 privacy leak detected!" >&2
  exit 1
fi
