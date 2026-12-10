#!/bin/bash
# Comment ratchet (cleanup-comments skill): fails when the non-docstring comment lines in the
# cleaned files pass the ceiling. Raise CEILING by one only in the commit that adds a new keep.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CEILING=683
FILES=(
  crates/owo-audio/src/meter.rs
  crates/owo-audio/src/pipeline.rs
  crates/owo-audio/src/preroll.rs
  crates/owo-macos/shaders/owo_pill.metal
  crates/owo-asr/src/coreml_ane.rs
  crates/owo-asr/swift/coreml_ane_shim.swift
  crates/owo-asr/swift/apple_speech_shim.swift
  crates/owo-app/src/commands/dictation_io.rs
  crates/owo-app/src/commands/doctor.rs
  crates/owo-app/src/commands/eval.rs
  crates/owo-app/src/commands/mod.rs
  crates/owo-app/src/commands/tests.rs
  crates/owo-asr/src/session.rs
  crates/owo-asr/tests/progressive_session_tests.rs
  crates/owo-store/tests/control_socket_tests.rs
  crates/owo-dictation/src/itn.rs
  crates/owo-app/src/ui_host.rs
  crates/owo-app/src/live_app/audio_run.rs
  crates/owo-app/src/live_app/coordinator.rs
  crates/owo-app/src/live_app/ipc_bridge.rs
  crates/owo-app/src/live_app/mod.rs
  crates/owo-app/src/live_app/tests.rs
  crates/owo-app/src/live_app/worker.rs
  crates/owo-app/tests/e2e_integration.rs
  crates/owo-core-xpc/tests/xpc_core_tests.rs
  crates/owo-dictation/src/guard.rs
  crates/owo-dictation/tests/dictation_tests.rs
  crates/owo-eval/src/safety.rs
  crates/owo-eval/tests/eval_suite.rs
  crates/owo-app/src/feedback_cli.rs
  crates/owo-app/src/bin/owo_speak.rs
  crates/owo-app/src/error.rs
  scripts/ci.sh
  scripts/privacy-gate.sh
  crates/owo-llm/src/deterministic.rs
  crates/owo-llm/tests/llm_tests.rs
  crates/owo-fetch/src/manifest.rs
  crates/owo-fetch/models.toml
  crates/owo-app/src/bin/owo_ui.rs
  crates/owo-app/src/lib.rs
  crates/owo-app/src/mcp.rs
  crates/owo-asr/tests/backend_features_tests.rs
  crates/owo-asr/tests/model_path_tests.rs
  crates/owo-audio/src/auhal.rs
  crates/owo-core/src/fs.rs
  crates/owo-core/tests/fs_tests.rs
  crates/owo-eval/src/report.rs
  crates/owo-fetch/src/fs_ops.rs
  crates/owo-fetch/src/main.rs
  crates/owo-fetch/src/paths.rs
  crates/owo-fetch/tests/integration_offline.rs
  crates/owo-llm/src/lifecycle.rs
  crates/owo-macos/src/context.rs
  crates/owo-macos/src/event_tap.rs
  crates/owo-macos/src/metal_waveform.rs
  crates/owo-macos/Cargo.toml
  crates/owo-llm/src/lib.rs
  crates/owo-llm/src/error.rs
  crates/owo-llm/Cargo.toml
  scripts/comment-ratchet.sh
  crates/owo-macos/src/theme.rs
  crates/owo-macos/tests/macos_tests.rs
  crates/owo-meeting/src/session.rs
  crates/owo-meeting/src/tap.rs
  crates/owo-meeting/tests/meeting_integration.rs
  crates/owo-qwen3-metal/benches/metal_kernels_bench.rs
  crates/owo-qwen3-metal/src/engine.rs
  crates/owo-qwen3-metal/src/reference.rs
  crates/owo-qwen3-metal/tests/metal_parity_tests.rs
  crates/owo-store/src/control_socket.rs
  crates/owo-store/src/model.rs
  crates/owo-store/tests/feedback_tests.rs
  crates/owo-store/tests/store_tests.rs
  crates/owo-store/tests/vocab_tests.rs
  crates/owo-dictation/src/code_format.rs
  crates/owo-dictation/src/prompt.rs
  crates/owo-core-xpc/src/shmem.rs
  crates/owo-meeting/src/config.rs
  crates/owo-meeting/src/diarizer.rs
  crates/owo-meeting/src/lib.rs
  crates/owo-meeting/src/merger.rs
  crates/owo-app/src/cli.rs
  crates/owo-core/src/domain.rs
  crates/owo-core/src/memory.rs
  crates/owo-core/tests/crypto_tests.rs
  crates/owo-store/Cargo.toml
  crates/owo-store/src/lib.rs
  deny.toml
  Cargo.toml
  crates/owo-core/src/crypto.rs
  crates/owo-fetch/Cargo.toml
  scripts/audit-zero-net.sh
  scripts/bundle-app.sh
  scripts/test-uninstall.sh
  scripts/uninstall.sh
  scripts/validate-component-manifest.sh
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
    # Shell has no docstring syntax: a comment block above an UPPER_CASE constant or a
    # function is its docstring, and so is the header right under the shebang.
    *.sh) awk 'NR == 1 && /^#!/ { next }
      /^[[:space:]]*#/ { if (!run) start = NR; run++; next }
      { if (run && start != 2 && $0 !~ /^[A-Z_][A-Z0-9_]*=/ && $0 !~ /^[a-z_][a-z0-9_]*\(\)/) n += run; run = 0 }
      END { if (run && start != 2) n += run; print n + 0 }' "$2" ;;
    # TOML has no docstring syntax either: its leading header block is the file's docstring.
    *.toml) awk '/^[[:space:]]*#/ { if (NR == 1) hdr = 1; if (!hdr) n++; next } { hdr = 0 } END { print n + 0 }' "$2" ;;
    *) echo "ERROR: comment ratchet has no rule for $1" >&2; return 1 ;;
  esac
}

rs_sample="$(count_comments s.rs <(printf '%s\n' '//! doc' '/// doc' '// one' 'x(); // two' 'u("https://a");'))"
metal_sample="$(count_comments s.metal <(printf '%s\n' '/// doc' '// one' '//! one'))"
sh_sample="$(count_comments s.sh <(printf '%s\n' '#!/bin/bash' '# header' 'set -e' '# doc' 'X=1' '# doc' 'f() {' '  # one' '  y=2' '}' '# two' 'z=3'))"
if [ "$rs_sample" -ne 2 ] || [ "$metal_sample" -ne 2 ] || [ "$sh_sample" -ne 2 ]; then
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
