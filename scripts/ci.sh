#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Checking verbatim Apache-2.0 LICENSE"
if grep -q "certain conditions" LICENSE; then
  echo "ERROR: LICENSE contains mutated GPL wording" >&2
  exit 1
fi
if [ "$(wc -l < LICENSE | tr -d ' ')" -ne 201 ]; then
  echo "ERROR: LICENSE must be verbatim 201-line official Apache-2.0 text" >&2
  exit 1
fi

echo "==> Checking shell script syntax"
bash -n scripts/bundle-app.sh scripts/audit-zero-net.sh scripts/ci.sh scripts/comment-ratchet.sh scripts/make-icon.sh scripts/release.sh scripts/wall-clock-guard.sh

echo "==> Running comment ratchet"
./scripts/comment-ratchet.sh

echo "==> Checking tests for sub-second wall-clock asserts (#113)"
./scripts/wall-clock-guard.sh

echo "==> Running ADR-0002 privacy leak gate"
if git grep -nE '(/Users/[a-zA-Z0-9._-]+/|/Volumes/[a-zA-Z0-9._-]+/|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+|BEGIN .* PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|sk-ant-[A-Za-z0-9]{10,}|sk-proj-[A-Za-z0-9]{10,})' -- ':!scripts/ci.sh' ':!.owo-spec/**' ':!docs/research/**'; then
  echo "ERROR: ADR-0002 privacy leak detected!" >&2
  exit 1
fi

if [ -f "Cargo.toml" ]; then
  echo "==> Running cargo fmt --check"
  cargo fmt --all -- --check

  echo "==> Running cargo clippy"
  cargo clippy --workspace --all-targets -- -D warnings

  echo "==> Running cargo test"
  cargo test --workspace --locked

  echo "==> Running owo-speak eval (S1/S2/S3 zero-tolerance + Wispr formatting CI gates)"
  cargo run --locked -p owo-app -- eval --suite all --backend deterministic --baseline evals/baselines/ci_deterministic_v1.json

  echo "==> Verifying zero networking crates in core runtime"
  if command -v cargo-deny >/dev/null 2>&1 && [ -f "deny.toml" ]; then
    cargo deny check bans
  fi

  echo "==> Regenerating app icon from bundle/icon/make-icon.swift (iconset sizes + iconutil pack)"
  ./scripts/make-icon.sh "target/icon-check.icns"
  # Warning only: CoreGraphics anti-aliasing may differ by a few bytes across macOS releases.
  if ! cmp -s target/icon-check.icns bundle/OwO-Speak.icns; then
    echo "WARNING: bundle/OwO-Speak.icns differs from the generator output; run ./scripts/make-icon.sh if the generator changed" >&2
  fi

  echo "==> Building OwO Speak.app bundle and running zero-network binary audit"
  ./scripts/bundle-app.sh
fi

if [ -f "crates/owo-fetch/Cargo.toml" ]; then
  echo "==> Running cargo fmt --check (owo-fetch)"
  cargo fmt --manifest-path crates/owo-fetch/Cargo.toml -- --check

  echo "==> Running cargo clippy (owo-fetch)"
  cargo clippy --manifest-path crates/owo-fetch/Cargo.toml --all-targets -- -D warnings

  echo "==> Running cargo test (owo-fetch)"
  cargo test --manifest-path crates/owo-fetch/Cargo.toml --locked

  echo "==> Verifying scoped cargo-deny policy (owo-fetch)"
  if command -v cargo-deny >/dev/null 2>&1 && [ -f "crates/owo-fetch/deny.toml" ]; then
    cargo deny --manifest-path crates/owo-fetch/Cargo.toml --config crates/owo-fetch/deny.toml check bans licenses sources
  fi
fi

echo "==> All CI checks passed"
