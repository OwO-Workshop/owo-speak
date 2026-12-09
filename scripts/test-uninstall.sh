#!/bin/bash
# Integration and safety tests for scripts/uninstall.sh.
# Runs in an isolated 0700 sandbox under $TMPDIR (never /tmp) with stubbed macOS tools.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT="$ROOT_DIR/scripts/uninstall.sh"

fail() {
  printf 'FAIL: %s\n' "$1" >&2
  exit 1
}

assert_exists() {
  if [ ! -e "$1" ] && [ ! -L "$1" ]; then
    fail "expected path to exist: $1"
  fi
}

assert_absent() {
  if [ -e "$1" ] || [ -L "$1" ]; then
    fail "expected path to be removed: $1"
  fi
}

assert_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if ! printf '%s\n' "$haystack" | grep -Fq -- "$needle"; then
    fail "$label: expected output to contain '$needle'"
  fi
}

assert_not_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if printf '%s\n' "$haystack" | grep -Fq -- "$needle"; then
    fail "$label: expected output NOT to contain '$needle'"
  fi
}

echo "==> [1/10] Checking scripts/uninstall.sh exists, is executable, and passes bash -n"
[ -x "$SCRIPT" ] || fail "scripts/uninstall.sh is missing or not executable"
/bin/bash -n "$SCRIPT"

TMP_BASE="${TMPDIR:-$ROOT_DIR/target}"
TMP_BASE="${TMP_BASE%/}"
mkdir -p -- "$TMP_BASE"
SANDBOX_RAW="$(mktemp -d "$TMP_BASE/owo-uninstall-test.XXXXXX")"
chmod 0700 "$SANDBOX_RAW"
SANDBOX="$(cd "$SANDBOX_RAW" && pwd -P)"
cleanup() {
  rm -rf -- "$SANDBOX"
}
trap cleanup EXIT INT TERM

STUB_BIN="$SANDBOX/bin"
LOG_FILE="$SANDBOX/actions.log"
mkdir -p -- "$STUB_BIN"
chmod 0700 "$STUB_BIN"

write_stub() {
  local name="$1"
  local body="$2"
  printf '#!/bin/bash\nset -euo pipefail\n%s\n' "$body" > "$STUB_BIN/$name"
  chmod 0755 "$STUB_BIN/$name"
}

write_stub "launchctl" 'printf "launchctl %s\n" "$*" >> "$OWO_TEST_LOG"'
write_stub "osascript" 'printf "osascript %s\n" "$*" >> "$OWO_TEST_LOG"'
write_stub "defaults" 'printf "defaults %s\n" "$*" >> "$OWO_TEST_LOG"'
write_stub "pgrep" 'exit 1'
write_stub "pkill" 'printf "pkill %s\n" "$*" >> "$OWO_TEST_LOG"'
write_stub "security" '
printf "security %s\n" "$*" >> "$OWO_TEST_LOG"
if [ -n "${OWO_TEST_VAULT_CHECK:-}" ] && [ ! -d "$OWO_TEST_VAULT_CHECK" ]; then
  printf "ORDER VIOLATION: vault deleted before security key deletion!\n" >&2
  exit 99
fi
exit "${OWO_TEST_SECURITY_RC:-0}"
'
write_stub "tccutil" 'printf "tccutil %s\n" "$*" >> "$OWO_TEST_LOG"'

setup_fixture() {
  local case_dir="$1"
  local fake_home="$case_dir/home"
  local fake_apps="$case_dir/Applications"

  rm -rf -- "$case_dir"
  mkdir -p -- \
    "$fake_apps/OwO Speak.app/Contents/MacOS" \
    "$fake_apps/OwO Speak.app/Contents/Resources" \
    "$fake_home/Applications/OwO Speak.app/Contents/MacOS" \
    "$fake_home/.local/bin" \
    "$fake_home/.config/owo" \
    "$fake_home/Library/LaunchAgents" \
    "$fake_home/Library/Application Support/owo/speak/vault/transcripts" \
    "$fake_home/Library/Application Support/owo/speak/feedback" \
    "$fake_home/Library/Caches/dev.constdecimalserrno.owo-speak" \
    "$fake_home/Library/Caches/dev.constdecimalserrno.owo-speak.core" \
    "$fake_home/Library/Containers/dev.constdecimalserrno.owo-speak.core/Data/Library/Application Support/owo-speak/models" \
    "$fake_home/Library/Preferences" \
    "$fake_home/Library/Saved Application State/dev.constdecimalserrno.owo-speak.savedState"

  printf 'plist\n' > "$fake_home/Library/LaunchAgents/dev.constdecimalserrno.owo-speak.plist"
  printf 'cli-target\n' > "$case_dir/external-cli-bin"
  ln -s "$case_dir/external-cli-bin" "$fake_home/.local/bin/owo-speak"
  printf 'bin\n' > "$fake_home/.local/bin/owo-fetch"
  printf 'sock\n' > "$fake_home/Library/Application Support/owo/speak/control.sock"
  printf 'enc-dict\n' > "$fake_home/Library/Application Support/owo/speak/vault/dictionary.owoe"
  printf 'enc-tr\n' > "$fake_home/Library/Application Support/owo/speak/vault/transcripts/t1.owoe"
  printf 'enc-fb\n' > "$fake_home/Library/Application Support/owo/speak/feedback/f1.owoe"
  printf 'schema_version = 1\n' > "$fake_home/.config/owo/speak.toml"
  printf 'local_override = true\n' > "$fake_home/.config/owo/speak.local.toml"
  printf 'other = 1\n' > "$fake_home/.config/owo/owo.toml"
  printf 'prefs\n' > "$fake_home/Library/Preferences/dev.constdecimalserrno.owo-speak.plist"
  printf 'state\n' > "$fake_home/Library/Saved Application State/dev.constdecimalserrno.owo-speak.savedState/data.data"
  printf 'model\n' > "$fake_home/Library/Containers/dev.constdecimalserrno.owo-speak.core/Data/Library/Application Support/owo-speak/models/m.bin"
}

run_uninstall() {
  local fake_home="$1"
  local fake_apps="$2"
  shift 2
  : > "$LOG_FILE"
  HOME="$fake_home" \
  OWO_SPEAK_UNINSTALL_APPLICATIONS_DIR="$fake_apps" \
  OWO_TEST_LOG="$LOG_FILE" \
  OWO_TEST_VAULT_CHECK="$fake_home/Library/Application Support/owo/speak/vault" \
  PATH="$STUB_BIN:/usr/bin:/bin" \
  /bin/bash "$SCRIPT" "$@"
}

echo "==> [2/10] Testing --dry-run and --purge-data --dry-run (zero mutations)"
CASE_DRY="$SANDBOX/case-dry"
setup_fixture "$CASE_DRY"
out_t1="$(run_uninstall "$CASE_DRY/home" "$CASE_DRY/Applications" --dry-run)"
assert_contains "$out_t1" "OwO Speak.app" "tier-1 dry-run"
assert_contains "$out_t1" "control.sock" "tier-1 dry-run"
assert_not_contains "$out_t1" "delete-generic-password" "tier-1 dry-run"
assert_not_contains "$out_t1" "tccutil" "tier-1 dry-run"
assert_exists "$CASE_DRY/Applications/OwO Speak.app"
assert_exists "$CASE_DRY/home/Library/Application Support/owo/speak/control.sock"
[ ! -s "$LOG_FILE" ] || fail "tier-1 --dry-run invoked external commands"

out_t2="$(run_uninstall "$CASE_DRY/home" "$CASE_DRY/Applications" --purge-data --dry-run)"
assert_contains "$out_t2" "transcript-master-key-v1" "tier-2 dry-run"
assert_contains "$out_t2" "feedback-master-key-v1" "tier-2 dry-run"
assert_contains "$out_t2" "speak.toml" "tier-2 dry-run"
assert_contains "$out_t2" "speak.local.toml" "tier-2 dry-run"
assert_contains "$out_t2" "savedState" "tier-2 dry-run"
assert_contains "$out_t2" "tccutil reset All dev.constdecimalserrno.owo-speak" "tier-2 dry-run"
assert_exists "$CASE_DRY/home/Library/Application Support/owo/speak/vault/dictionary.owoe"
assert_exists "$CASE_DRY/home/.config/owo/speak.toml"
assert_exists "$CASE_DRY/home/.config/owo/speak.local.toml"
[ ! -s "$LOG_FILE" ] || fail "tier-2 --dry-run invoked external commands"

echo "==> [3/10] Testing unknown flag and non-TTY confirmation fail closed"
if run_uninstall "$CASE_DRY/home" "$CASE_DRY/Applications" --bogus-flag >/dev/null 2>&1; then
  fail "expected unknown flag to fail closed"
fi
if run_uninstall "$CASE_DRY/home" "$CASE_DRY/Applications" </dev/null >/dev/null 2>&1; then
  fail "expected non-TTY invocation without --yes to fail closed"
fi
assert_exists "$CASE_DRY/Applications/OwO Speak.app"

echo "==> [4/10] Testing Tier-1 (--yes) removes app/binaries/socket/caches, unlinks CLI symlink safely, and preserves vaults & config"
CASE_T1="$SANDBOX/case-t1"
setup_fixture "$CASE_T1"
run_uninstall "$CASE_T1/home" "$CASE_T1/Applications" --yes >/dev/null
assert_absent "$CASE_T1/Applications/OwO Speak.app"
assert_absent "$CASE_T1/home/Applications/OwO Speak.app"
assert_absent "$CASE_T1/home/.local/bin/owo-speak"
assert_exists "$CASE_T1/external-cli-bin"
assert_absent "$CASE_T1/home/.local/bin/owo-fetch"
assert_absent "$CASE_T1/home/Library/LaunchAgents/dev.constdecimalserrno.owo-speak.plist"
assert_absent "$CASE_T1/home/Library/Application Support/owo/speak/control.sock"
assert_absent "$CASE_T1/home/Library/Caches/dev.constdecimalserrno.owo-speak"
assert_absent "$CASE_T1/home/Library/Caches/dev.constdecimalserrno.owo-speak.core"
# Tier-1 MUST keep vaults, config, XPC models, saved state, and Keychain/TCC untouched.
assert_exists "$CASE_T1/home/Library/Application Support/owo/speak/vault/dictionary.owoe"
assert_exists "$CASE_T1/home/Library/Application Support/owo/speak/vault/transcripts/t1.owoe"
assert_exists "$CASE_T1/home/Library/Application Support/owo/speak/feedback/f1.owoe"
assert_exists "$CASE_T1/home/.config/owo/speak.toml"
assert_exists "$CASE_T1/home/.config/owo/speak.local.toml"
assert_exists "$CASE_T1/home/.config/owo/owo.toml"
assert_exists "$CASE_T1/home/Library/Containers/dev.constdecimalserrno.owo-speak.core"
assert_exists "$CASE_T1/home/Library/Saved Application State/dev.constdecimalserrno.owo-speak.savedState"
if grep -q "security " "$LOG_FILE"; then
  fail "Tier-1 must not delete Keychain keys"
fi
if grep -q "tccutil " "$LOG_FILE"; then
  fail "Tier-1 must not reset TCC grants"
fi
if grep -q "osascript " "$LOG_FILE"; then
  fail "stop_runtime must not launch stopped app via osascript when owo-ui is not running"
fi

echo "==> [5/10] Testing Tier-2 (--purge-data --yes) deletes Keychain keys FIRST, then vaults, configs, prefs, saved state, and TCC"
CASE_T2="$SANDBOX/case-t2"
setup_fixture "$CASE_T2"
run_uninstall "$CASE_T2/home" "$CASE_T2/Applications" --purge-data --yes >/dev/null
assert_absent "$CASE_T2/Applications/OwO Speak.app"
assert_absent "$CASE_T2/home/Library/Application Support/owo/speak"
assert_absent "$CASE_T2/home/Library/Containers/dev.constdecimalserrno.owo-speak.core"
assert_absent "$CASE_T2/home/.config/owo/speak.toml"
assert_absent "$CASE_T2/home/.config/owo/speak.local.toml"
assert_absent "$CASE_T2/home/Library/Preferences/dev.constdecimalserrno.owo-speak.plist"
assert_absent "$CASE_T2/home/Library/Saved Application State/dev.constdecimalserrno.owo-speak.savedState"
# Sibling OwO config files outside speak must remain intact.
assert_exists "$CASE_T2/home/.config/owo/owo.toml"
log_t2="$(cat "$LOG_FILE")"
assert_contains "$log_t2" "security delete-generic-password -s dev.constdecimalserrno.owo-speak -a transcript-master-key-v1" "tier-2 keychain transcript key"
assert_contains "$log_t2" "security delete-generic-password -s dev.constdecimalserrno.owo-speak -a feedback-master-key-v1" "tier-2 keychain feedback key"
assert_contains "$log_t2" "defaults delete dev.constdecimalserrno.owo-speak" "tier-2 defaults flush"
assert_contains "$log_t2" "tccutil reset All dev.constdecimalserrno.owo-speak" "tier-2 tcc app"
assert_contains "$log_t2" "tccutil reset All dev.constdecimalserrno.owo-speak.core" "tier-2 tcc xpc"

echo "==> [6/10] Testing Keychain rc=44 (already absent) is idempotent and unexpected error fails closed before vault deletion"
CASE_KC44="$SANDBOX/case-kc44"
setup_fixture "$CASE_KC44"
OWO_TEST_SECURITY_RC=44 run_uninstall "$CASE_KC44/home" "$CASE_KC44/Applications" --purge-data --yes >/dev/null
assert_absent "$CASE_KC44/home/Library/Application Support/owo/speak"

CASE_KCERR="$SANDBOX/case-kcerr"
setup_fixture "$CASE_KCERR"
if OWO_TEST_SECURITY_RC=1 run_uninstall "$CASE_KCERR/home" "$CASE_KCERR/Applications" --purge-data --yes >/dev/null 2>&1; then
  fail "expected non-44 Keychain error to fail closed"
fi
assert_exists "$CASE_KCERR/home/Library/Application Support/owo/speak/vault/dictionary.owoe"
assert_exists "$CASE_KCERR/home/.config/owo/speak.toml"

echo "==> [7/10] Testing preflight symlink refusal aborts BEFORE any Keychain deletion or mutation"
CASE_SYM="$SANDBOX/case-sym"
setup_fixture "$CASE_SYM"
VICTIM="$SANDBOX/victim-dir"
mkdir -p -- "$VICTIM"
printf 'keep-me\n' > "$VICTIM/precious.txt"
rm -rf -- "$CASE_SYM/home/Library/Application Support/owo/speak"
ln -s "$VICTIM" "$CASE_SYM/home/Library/Application Support/owo/speak"
if run_uninstall "$CASE_SYM/home" "$CASE_SYM/Applications" --purge-data --yes >/dev/null 2>&1; then
  fail "expected symlinked speak data dir to fail closed"
fi
assert_exists "$VICTIM/precious.txt"
assert_exists "$CASE_SYM/Applications/OwO Speak.app"
[ ! -s "$LOG_FILE" ] || fail "symlink refusal must abort before invoking security/launchctl/tccutil"

CASE_SYM_CFG="$SANDBOX/case-sym-cfg"
setup_fixture "$CASE_SYM_CFG"
rm -f -- "$CASE_SYM_CFG/home/.config/owo/speak.toml"
ln -s "$VICTIM/precious.txt" "$CASE_SYM_CFG/home/.config/owo/speak.toml"
if run_uninstall "$CASE_SYM_CFG/home" "$CASE_SYM_CFG/Applications" --purge-data --yes >/dev/null 2>&1; then
  fail "expected symlinked speak.toml to fail closed"
fi
assert_exists "$VICTIM/precious.txt"
assert_exists "$CASE_SYM_CFG/Applications/OwO Speak.app"
assert_exists "$CASE_SYM_CFG/home/Library/Application Support/owo/speak/vault/dictionary.owoe"
[ ! -s "$LOG_FILE" ] || fail "symlinked speak.toml must abort before invoking security/launchctl/tccutil"

echo "==> [8/10] Testing unsafe HOME rejection (/, ///, /., .., newline)"
for bad_home in "/" "///" "/." "$SANDBOX/../escape" $'/var/empty\n/tmp'; do
  if HOME="$bad_home" OWO_SPEAK_UNINSTALL_APPLICATIONS_DIR="$CASE_DRY/Applications" /bin/bash "$SCRIPT" --dry-run >/dev/null 2>&1; then
    fail "expected unsafe HOME to fail closed: $bad_home"
  fi
done

echo "==> [9/10] Testing Tier-2 prefers bundled owo-speak internal-keychain-purge over security CLI and fails closed on error"
CASE_SPEAK="$SANDBOX/case-speak-purge"
setup_fixture "$CASE_SPEAK"
SPEAK_STUB_TEMPLATE="$SANDBOX/owo-speak-stub"
cat > "$SPEAK_STUB_TEMPLATE" <<'EOF'
#!/bin/bash
set -euo pipefail
printf "owo-speak %s\n" "$*" >> "$OWO_TEST_LOG"
if [ -n "${OWO_TEST_VAULT_CHECK:-}" ] && [ ! -d "$OWO_TEST_VAULT_CHECK" ]; then
  printf "ORDER VIOLATION: vault deleted before owo-speak key purge!\n" >&2
  exit 99
fi
exit "${OWO_TEST_SPEAK_PURGE_RC:-0}"
EOF
chmod 0755 "$SPEAK_STUB_TEMPLATE"
cp "$SPEAK_STUB_TEMPLATE" "$CASE_SPEAK/Applications/OwO Speak.app/Contents/MacOS/owo-speak"

out_speak_dry="$(run_uninstall "$CASE_SPEAK/home" "$CASE_SPEAK/Applications" --purge-data --dry-run)"
assert_contains "$out_speak_dry" "internal-keychain-purge --account transcript-master-key-v1 --yes" "tier-2 dry-run with owo-speak"
assert_contains "$out_speak_dry" "internal-keychain-purge --account feedback-master-key-v1 --yes" "tier-2 dry-run with owo-speak"
assert_not_contains "$out_speak_dry" "security delete-generic-password" "tier-2 dry-run with owo-speak"
[ ! -s "$LOG_FILE" ] || fail "tier-2 dry-run with owo-speak invoked external commands"

run_uninstall "$CASE_SPEAK/home" "$CASE_SPEAK/Applications" --purge-data --yes >/dev/null
log_speak="$(cat "$LOG_FILE")"
assert_contains "$log_speak" "owo-speak internal-keychain-purge --account transcript-master-key-v1 --yes" "tier-2 owo-speak transcript purge"
assert_contains "$log_speak" "owo-speak internal-keychain-purge --account feedback-master-key-v1 --yes" "tier-2 owo-speak feedback purge"
assert_not_contains "$log_speak" "security delete-generic-password" "tier-2 owo-speak must not fall back to security CLI on success"
assert_absent "$CASE_SPEAK/home/Library/Application Support/owo/speak"

CASE_SPEAK_ERR="$SANDBOX/case-speak-purge-err"
setup_fixture "$CASE_SPEAK_ERR"
cp "$SPEAK_STUB_TEMPLATE" "$CASE_SPEAK_ERR/Applications/OwO Speak.app/Contents/MacOS/owo-speak"
if OWO_TEST_SPEAK_PURGE_RC=1 run_uninstall "$CASE_SPEAK_ERR/home" "$CASE_SPEAK_ERR/Applications" --purge-data --yes >/dev/null 2>&1; then
  fail "expected owo-speak internal-keychain-purge failure to fail closed"
fi
assert_exists "$CASE_SPEAK_ERR/home/Library/Application Support/owo/speak/vault/dictionary.owoe"
if grep -q "security " "$LOG_FILE"; then
  fail "owo-speak purge failure must fail closed without falling back to security CLI"
fi

CASE_SPEAK_LEGACY="$SANDBOX/case-speak-purge-legacy"
setup_fixture "$CASE_SPEAK_LEGACY"
cp "$SPEAK_STUB_TEMPLATE" "$CASE_SPEAK_LEGACY/Applications/OwO Speak.app/Contents/MacOS/owo-speak"
OWO_TEST_SPEAK_PURGE_RC=2 run_uninstall "$CASE_SPEAK_LEGACY/home" "$CASE_SPEAK_LEGACY/Applications" --purge-data --yes >/dev/null
log_legacy="$(cat "$LOG_FILE")"
assert_contains "$log_legacy" "owo-speak internal-keychain-purge --account transcript-master-key-v1 --yes" "legacy owo-speak attempted first"
assert_contains "$log_legacy" "security delete-generic-password -s dev.constdecimalserrno.owo-speak -a transcript-master-key-v1" "legacy exit 2 falls back to security CLI"
assert_absent "$CASE_SPEAK_LEGACY/home/Library/Application Support/owo/speak"

echo "==> [10/10] Testing --help exits 0"
help_out="$(/bin/bash "$SCRIPT" --help)"
assert_contains "$help_out" "--purge-data" "help text"

echo "==> All uninstall.sh tests passed"
