#!/usr/bin/env bash
# Copies compare-wispr into an OwO Speak.app before it is signed: the file OwO Macros' ⌘O ×2 runs
# (Contents/Resources/scripts/compare-wispr) plus the modules it imports (scripts/compare-wispr-lib/).
set -euo pipefail

APP_DIR="${1:?usage: install-into-app.sh <path to OwO Speak.app>}"
SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$APP_DIR/Contents/Resources/scripts"

install -d -m 0755 "$SCRIPTS_DIR" "$SCRIPTS_DIR/compare-wispr-lib"
install -m 0755 "$SOURCE_DIR/compare-wispr" "$SCRIPTS_DIR/compare-wispr"
install -m 0644 "$SOURCE_DIR/run_state.py" "$SOURCE_DIR/runner.py" "$SOURCE_DIR/wispr.py" "$SCRIPTS_DIR/compare-wispr-lib/"
[ -x "$SCRIPTS_DIR/compare-wispr" ] || { echo "ERROR: compare-wispr missing from $SCRIPTS_DIR" >&2; exit 1; }
