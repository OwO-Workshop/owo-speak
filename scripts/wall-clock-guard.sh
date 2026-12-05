#!/bin/bash
# Wall-clock guard (#113): fails when a non-#[ignore] #[test] body reads `.elapsed()`, or puts a
# sub-second Duration on the same line as `Instant`, `recv_timeout` or a deadline. Shared CI
# runners preempt test threads, so such checks flake; keep them as #[ignore] twins (PRs #94,
# #110). Deadline hang guards built with `Duration::from_secs` pass.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# shortcut: line-based awk. It misses a bound split across lines, `duration_since` math, timing
# in non-#[test] helpers or asserted through production metrics, and brace counting ignores
# braces in string literals. Upgrade to a syn-based check if one of those ever slips through.
GUARD_AWK='
FNR == 1 { pending = 0; ignored = 0; in_test = 0 }
/^[[:space:]]*#\[ignore/ { ignored = 1 }
/^[[:space:]]*#\[test\]/ { pending = 1 }
/(^|[[:space:]])fn[[:space:]]/ {
  if (pending) { in_test = !ignored; depth = 0; opened = 0 }
  pending = 0; ignored = 0
}
in_test {
  if ($0 ~ /\.elapsed\(\)/ ||
      ($0 ~ /Duration::from_(millis|micros|nanos)\(/ && $0 ~ /Instant|recv_timeout|deadline/)) {
    printf "%s:%d: %s\n", FILENAME, FNR, $0
    bad = 1
  }
  line = $0
  opens = gsub(/\{/, "", line)
  closes = gsub(/\}/, "", line)
  depth += opens - closes
  if (opens > 0) opened = 1
  if (opened && depth <= 0) in_test = 0
}
END { exit bad }
'

# Self-check: the fixture's violations sit on lines 5, 13 and 23; the ignored twins (attribute
# on either side of #[test]), the 10 s hang guard and the helper pass.
FIXTURE='#[test]
fn flaky() {
    let start = Instant::now();
    work();
    assert!(start.elapsed() < Duration::from_millis(120));
}

#[test]
fn hang_guard_and_flaky_recv() {
    let deadline = Instant::now() + Duration::from_secs(10);
    while busy() && Instant::now() < deadline {}
    let got = rx
        .recv_timeout(Duration::from_millis(50));
}

#[ignore = "wall-clock perf gate"]
#[test]
fn twin_attribute_first() {
    assert!(start.elapsed() < Duration::from_millis(120));
}

#[test] fn one_line_header() {
    assert!(start.elapsed() < Duration::from_millis(120));
}

#[test]
#[ignore = "wall-clock perf gate"]
fn twin() {
    assert!(start.elapsed() < Duration::from_millis(120));
}

fn helper() -> Duration {
    start.elapsed()
}'
if self_check="$(printf '%s\n' "$FIXTURE" | awk "$GUARD_AWK")"; then
  echo "ERROR: wall-clock guard self-check missed the fixture violations" >&2
  exit 1
fi
if [ "$(printf '%s\n' "$self_check" | cut -d: -f2 | tr '\n' ' ')" != "5 13 23 " ]; then
  echo "ERROR: wall-clock guard self-check flagged the wrong lines: $self_check" >&2
  exit 1
fi

if ! git ls-files -z 'crates/*.rs' | xargs -0 awk "$GUARD_AWK"; then
  echo "ERROR: non-ignored test asserts a sub-second wall-clock bound; make it deterministic and keep the timing check as an #[ignore] twin" >&2
  exit 1
fi
