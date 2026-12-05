#!/bin/bash
# Wall-clock guard (#113): fails when a non-#[ignore] #[test] body reads `.elapsed()`, or puts a
# sub-second Duration next to `Instant`, `recv_timeout` or a deadline. Shared CI runners preempt
# test threads, so such checks flake; keep them as #[ignore] twins (PRs #94, #110). Hang guards
# of 1 s or more (`Duration::from_secs`) pass.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# shortcut: brace counting ignores braces inside string and char literals; a test with an
# unbalanced `"{"` would end its body early. Upgrade to a syn-based check if that ever bites.
GUARD_AWK='
FNR == 1 { pending = 0; ignored = 0; in_test = 0; depth = 0; opened = 0 }
/^[[:space:]]*#\[test\]/ { pending = 1; ignored = 0; next }
pending && /^[[:space:]]*#\[ignore/ { ignored = 1; next }
pending && /(^|[[:space:]])fn[[:space:]]/ { pending = 0; in_test = !ignored; depth = 0; opened = 0 }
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

# Self-check: the fixture holds exactly two violations (lines 5 and 13); the ignored twin and
# the 10 s hang guard pass.
mkdir -p "$ROOT_DIR/target"
fixture="$(mktemp -d "$ROOT_DIR/target/wall-clock-guard.XXXXXX")"
trap 'rm -rf "$fixture"' EXIT
cat > "$fixture/sample.rs" <<'RS'
#[test]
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

#[test]
#[ignore = "wall-clock perf gate"]
fn twin() {
    assert!(start.elapsed() < Duration::from_millis(120));
}

fn helper() -> Duration {
    start.elapsed()
}
RS
if self_check="$(awk "$GUARD_AWK" "$fixture/sample.rs")"; then
  echo "ERROR: wall-clock guard self-check missed the fixture violations" >&2
  exit 1
fi
if [ "$(printf '%s\n' "$self_check" | cut -d: -f2 | tr '\n' ' ')" != "5 13 " ]; then
  echo "ERROR: wall-clock guard self-check flagged the wrong lines: $self_check" >&2
  exit 1
fi

files=()
while IFS= read -r file; do
  files+=("$file")
done < <(git ls-files 'crates/*.rs')

if ! awk "$GUARD_AWK" "${files[@]}"; then
  echo "ERROR: non-ignored test asserts a sub-second wall-clock bound; make it deterministic and keep the timing check as an #[ignore] twin" >&2
  exit 1
fi
