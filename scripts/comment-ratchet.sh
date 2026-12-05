#!/bin/bash
# Comment ratchet (cleanup-comments skill): fails when the non-docstring comment lines in the
# cleaned files pass the ceiling. Raise CEILING by one only in the commit that adds a new keep.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CEILING=218
FILES=(
  crates/owo-audio/src/meter.rs
  crates/owo-audio/src/pipeline.rs
  crates/owo-macos/shaders/owo_pill.metal
  crates/owo-asr/src/coreml_ane.rs
  crates/owo-asr/swift/coreml_ane_shim.swift
  crates/owo-asr/swift/apple_speech_shim.swift
  crates/owo-app/src/commands.rs
  crates/owo-asr/src/session.rs
  crates/owo-asr/tests/progressive_session_tests.rs
  crates/owo-store/tests/control_socket_tests.rs
  crates/owo-dictation/src/itn.rs
  crates/owo-app/src/ui_host.rs
  crates/owo-app/src/live_app.rs
  crates/owo-app/tests/e2e_integration.rs
  crates/owo-core-xpc/tests/xpc_core_tests.rs
  crates/owo-dictation/src/guard.rs
  crates/owo-dictation/tests/dictation_tests.rs
  crates/owo-eval/src/safety.rs
  crates/owo-eval/tests/eval_suite.rs
)

# `//` not preceded by `/` or `:` (skips `///` and `https://`) and not followed by a docstring
# marker: `/` or `!` in Rust, `/` in Metal and Swift.
RS_RE='(^|[^/:])//([^/!]|$)'
METAL_RE='(^|[^/:])//([^/]|$)'

# Usage: count_comments <name-with-extension> <file>; the name picks the rule.
count_comments() {
  case "$1" in
    *.rs) grep -cE "$RS_RE" "$2" || true ;;
    *.metal | *.swift) grep -cE "$METAL_RE" "$2" || true ;;
    *) echo "ERROR: comment ratchet has no rule for $1" >&2; return 1 ;;
  esac
}

rs_sample="$(count_comments s.rs <(printf '%s\n' '//! doc' '/// doc' '// one' 'x(); // two' 'u("https://a");'))"
metal_sample="$(count_comments s.metal <(printf '%s\n' '/// doc' '// one' '//! one'))"
if [ "$rs_sample" -ne 2 ] || [ "$metal_sample" -ne 2 ]; then
  echo "ERROR: comment ratchet self-test failed" >&2
  exit 1
fi

total=0
for f in "${FILES[@]}"; do
  n="$(count_comments "$f" "$f")"
  echo "  $f: $n"
  total=$((total + n))
done

if [ "$total" -gt "$CEILING" ]; then
  echo "ERROR: $total non-docstring comment lines exceed the ceiling of $CEILING; sort them with the cleanup-comments skill" >&2
  exit 1
fi
echo "  total: $total (ceiling $CEILING)"
