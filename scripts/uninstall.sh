#!/bin/bash
# Clean removal script for OwO Speak (Tier-1 default, Tier-2 --purge-data crypto-shred).
# Conforms to OwO-Workshop/owo-spec policies/release-and-versioning.md §6 and policies/security.md §2 & §4.
set -euo pipefail

APP_BUNDLE_ID="dev.constdecimalserrno.owo-speak"
XPC_BUNDLE_ID="dev.constdecimalserrno.owo-speak.core"
KEYCHAIN_SERVICE="dev.constdecimalserrno.owo-speak"
KEYCHAIN_ACCOUNT_TRANSCRIPT="transcript-master-key-v1"
KEYCHAIN_ACCOUNT_FEEDBACK="feedback-master-key-v1"

PURGE_DATA=0
DRY_RUN=0
ASSUME_YES=0

usage() {
  cat <<'EOF'
Usage: uninstall.sh [OPTIONS]

Cleanly removes OwO Speak from this Mac.

Options:
  --purge-data   Tier-2 crypto-shred: delete macOS Keychain vault keys FIRST,
                 then remove encrypted vaults, XPC models/container, config
                 (~/.config/owo/speak.toml and speak.local.toml), preferences,
                 saved state, and reset TCC grants.
  --dry-run      Print every action and path without modifying the system.
  --yes          Non-interactive confirmation (for scripted / owo uninstall use).
  -h, --help     Show this help message and exit.

Default (Tier-1) stops running processes, unloads the LaunchAgent, and removes
OwO Speak.app, CLI helpers, runtime socket, and caches while preserving user
vaults, config, Keychain keys, and TCC permissions.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --purge-data) PURGE_DATA=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --yes) ASSUME_YES=1 ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'ERROR: unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [ "$DRY_RUN" -eq 0 ] && [ "$(id -u)" -eq 0 ]; then
  printf 'ERROR: do not run uninstall.sh as root/sudo; run as your normal macOS user.\n' >&2
  exit 1
fi

validate_root_dir() {
  local label="$1"
  local dir="$2"

  if [ -z "$dir" ]; then
    printf 'ERROR: %s is empty\n' "$label" >&2
    exit 1
  fi
  case "$dir" in
    *$'\n'*|*$'\r'*)
      printf 'ERROR: %s contains newline characters\n' "$label" >&2
      exit 1
      ;;
    /*) ;;
    *)
      printf 'ERROR: %s must be an absolute path: %s\n' "$label" "$dir" >&2
      exit 1
      ;;
  esac
  case "/$dir/" in
    */../*)
      printf 'ERROR: %s must not contain .. traversal: %s\n' "$label" "$dir" >&2
      exit 1
      ;;
  esac
  if printf '%s' "$dir" | LC_ALL=C grep -q '[[:cntrl:]]'; then
    printf 'ERROR: %s contains control characters\n' "$label" >&2
    exit 1
  fi
  if [ -L "$dir" ]; then
    printf 'ERROR: %s must not be a symlink: %s\n' "$label" "$dir" >&2
    exit 1
  fi
  if [ ! -d "$dir" ]; then
    printf 'ERROR: %s does not exist or is not a directory: %s\n' "$label" "$dir" >&2
    exit 1
  fi

  local canon
  canon="$(cd -- "$dir" && pwd -P)"
  if [ -z "$canon" ] || [ "$canon" = "/" ]; then
    printf 'ERROR: %s must not resolve to /\n' "$label" >&2
    exit 1
  fi
  printf '%s' "$canon"
}

HOME_DIR="$(validate_root_dir "HOME" "${HOME:-}")"
APPLICATIONS_DIR="$(validate_root_dir "APPLICATIONS_DIR" "${OWO_SPEAK_UNINSTALL_APPLICATIONS_DIR:-/Applications}")"

check_no_symlink_chain() {
  local base="$1"
  local rel="$2"
  local allow_leaf_symlink="$3"

  local IFS='/'
  local parts=()
  read -r -a parts <<< "$rel"

  local count="${#parts[@]}"
  local cur="$base"
  local idx=0
  local part
  for part in ${parts[@]+"${parts[@]}"}; do
    idx=$((idx + 1))
    [ -n "$part" ] || continue
    cur="$cur/$part"
    if [ "$idx" -eq "$count" ] && [ "$allow_leaf_symlink" = "yes" ]; then
      continue
    fi
    if [ -L "$cur" ]; then
      printf 'ERROR: refusing to follow symlink at: %s\n' "$cur" >&2
      exit 1
    fi
  done
}

validate_target() {
  local base="$1"
  local rel="$2"
  local kind="$3"
  local target="$base/$rel"

  local allow_leaf="no"
  if [ "$kind" = "cli" ]; then
    allow_leaf="yes"
  fi
  check_no_symlink_chain "$base" "$rel" "$allow_leaf"

  if [ ! -e "$target" ] && [ ! -L "$target" ]; then
    return 0
  fi

  case "$kind" in
    dir)
      if [ ! -d "$target" ]; then
        printf 'ERROR: expected directory at %s\n' "$target" >&2
        exit 1
      fi
      ;;
    file|cli)
      if [ -d "$target" ] && [ ! -L "$target" ]; then
        printf 'ERROR: expected file at %s, found directory\n' "$target" >&2
        exit 1
      fi
      ;;
    *)
      printf 'ERROR: invalid removal kind: %s\n' "$kind" >&2
      exit 1
      ;;
  esac
}

preflight_validate_all() {
  validate_target "$HOME_DIR" "Library/LaunchAgents/${APP_BUNDLE_ID}.plist" "file"
  validate_target "$APPLICATIONS_DIR" "OwO Speak.app" "dir"
  validate_target "$HOME_DIR" "Applications/OwO Speak.app" "dir"
  # Legacy $PATH cleanup for upgrades from pre-One-CLI installs (owo-speak now lives strictly inside OwO Speak.app/Contents/MacOS/).
  validate_target "$HOME_DIR" ".local/bin/owo-speak" "cli"
  validate_target "$HOME_DIR" ".local/bin/owo-fetch" "cli"
  validate_target "$HOME_DIR" "Library/Application Support/owo/speak/control.sock" "file"
  validate_target "$HOME_DIR" "Library/Caches/${APP_BUNDLE_ID}" "dir"
  validate_target "$HOME_DIR" "Library/Caches/${XPC_BUNDLE_ID}" "dir"

  if [ "$PURGE_DATA" -eq 1 ]; then
    validate_target "$HOME_DIR" "Library/Application Support/owo/speak" "dir"
    validate_target "$HOME_DIR" "Library/Containers/${XPC_BUNDLE_ID}" "dir"
    validate_target "$HOME_DIR" ".config/owo/speak.toml" "file"
    validate_target "$HOME_DIR" ".config/owo/speak.local.toml" "file"
    validate_target "$HOME_DIR" "Library/Preferences/${APP_BUNDLE_ID}.plist" "file"
    validate_target "$HOME_DIR" "Library/Saved Application State/${APP_BUNDLE_ID}.savedState" "dir"
  fi
}

remove_path() {
  local base="$1"
  local rel="$2"
  local kind="$3"
  local target="$base/$rel"

  validate_target "$base" "$rel" "$kind"

  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] remove %s: %s\n' "$kind" "$target"
    return 0
  fi

  if [ ! -e "$target" ] && [ ! -L "$target" ]; then
    return 0
  fi

  case "$kind" in
    dir)
      printf 'Removing directory: %s\n' "$target"
      rm -rf -- "$target"
      ;;
    file|cli)
      printf 'Removing file: %s\n' "$target"
      rm -f -- "$target"
      ;;
  esac
}

is_safe_bundle_binary() {
  local bundle_contents="$1"
  local macos_dir="${bundle_contents}/MacOS"
  local bin_path="${macos_dir}/owo-speak"
  [ ! -L "$bundle_contents" ] && [ ! -L "$macos_dir" ] && [ -f "$bin_path" ] && [ ! -L "$bin_path" ] && [ -x "$bin_path" ]
}

resolve_owo_speak_bin() {
  local script_parent
  script_parent="$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
  local contents_dir
  for contents_dir in \
    "${script_parent}" \
    "${APPLICATIONS_DIR}/OwO Speak.app/Contents" \
    "${HOME_DIR}/Applications/OwO Speak.app/Contents"; do
    if is_safe_bundle_binary "$contents_dir"; then
      printf '%s' "${contents_dir}/MacOS/owo-speak"
      return 0
    fi
  done
  return 0
}

delete_keychain_key() {
  local service="$1"
  local account="$2"
  local speak_bin
  speak_bin="$(resolve_owo_speak_bin)"

  if [ -n "$speak_bin" ]; then
    if [ "$DRY_RUN" -eq 1 ]; then
      printf '[dry-run] %s internal-keychain-purge --account %s --yes\n' "$speak_bin" "$account"
      return 0
    fi

    local rc=0
    "$speak_bin" internal-keychain-purge --account "$account" --yes >/dev/null 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
      printf 'Deleted Keychain key via owo-speak SecItemDelete: %s (%s)\n' "$account" "$service"
      return 0
    elif [ "$rc" -ne 2 ]; then
      printf 'ERROR: owo-speak internal-keychain-purge failed for %s (%s), exit code %d\n' "$account" "$service" "$rc" >&2
      exit 1
    fi
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] security delete-generic-password -s %s -a %s\n' "$service" "$account"
    return 0
  fi

  local rc=0
  security delete-generic-password -s "$service" -a "$account" >/dev/null 2>&1 || rc=$?
  if [ "$rc" -eq 0 ]; then
    printf 'Deleted Keychain key: %s (%s)\n' "$account" "$service"
  elif [ "$rc" -eq 44 ]; then
    printf 'Keychain key already absent: %s (%s)\n' "$account" "$service"
  else
    printf 'ERROR: failed to delete Keychain key %s (%s), exit code %d\n' "$account" "$service" "$rc" >&2
    exit 1
  fi
}

stop_runtime() {
  local uid
  uid="$(id -u)"
  local agent_rel="Library/LaunchAgents/${APP_BUNDLE_ID}.plist"
  local agent_path="${HOME_DIR}/${agent_rel}"

  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] launchctl bootout gui/%s %s\n' "$uid" "$agent_path"
    printf '[dry-run] stop processes: owo-ui, owo-core-xpc, owo-speak, owo-fetch\n'
    return 0
  fi

  if [ -e "$agent_path" ]; then
    printf 'Unloading LaunchAgent: %s\n' "$agent_path"
    launchctl bootout "gui/${uid}" "$agent_path" >/dev/null 2>&1 || true
  fi

  if pgrep -u "$uid" -x owo-ui >/dev/null 2>&1 && command -v osascript >/dev/null 2>&1; then
    osascript -e "tell application id \"${APP_BUNDLE_ID}\" to quit" >/dev/null 2>&1 || true
  fi

  local proc
  local signaled=0
  for proc in owo-ui owo-core-xpc owo-speak owo-fetch; do
    if pgrep -u "$uid" -x "$proc" >/dev/null 2>&1; then
      printf 'Stopping process: %s\n' "$proc"
      pkill -TERM -u "$uid" -x "$proc" >/dev/null 2>&1 || true
      signaled=1
    fi
  done

  if [ "$signaled" -eq 1 ]; then
    local tries=0
    while [ "$tries" -lt 10 ]; do
      local still_running=0
      for proc in owo-ui owo-core-xpc owo-speak owo-fetch; do
        if pgrep -u "$uid" -x "$proc" >/dev/null 2>&1; then
          still_running=1
          break
        fi
      done
      [ "$still_running" -eq 0 ] && break
      sleep 0.2
      tries=$((tries + 1))
    done
    for proc in owo-ui owo-core-xpc owo-speak owo-fetch; do
      if pgrep -u "$uid" -x "$proc" >/dev/null 2>&1; then
        pkill -KILL -u "$uid" -x "$proc" >/dev/null 2>&1 || true
      fi
    done
  fi
}

flush_preferences() {
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] defaults delete %s\n' "$APP_BUNDLE_ID"
    return 0
  fi
  if command -v defaults >/dev/null 2>&1; then
    defaults delete "$APP_BUNDLE_ID" >/dev/null 2>&1 || true
  fi
}

reset_tcc() {
  local bundle_id="$1"
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] tccutil reset All %s\n' "$bundle_id"
    return 0
  fi

  if command -v tccutil >/dev/null 2>&1; then
    printf 'Resetting TCC permissions: %s\n' "$bundle_id"
    tccutil reset All "$bundle_id" >/dev/null 2>&1 || printf 'WARNING: tccutil reset returned non-zero for %s\n' "$bundle_id" >&2
  fi
}

confirm_uninstall() {
  if [ "$DRY_RUN" -eq 1 ] || [ "$ASSUME_YES" -eq 1 ]; then
    return 0
  fi
  if [ ! -t 0 ]; then
    printf 'ERROR: refusing to run non-interactively without --yes (or pass --dry-run).\n' >&2
    exit 1
  fi

  if [ "$PURGE_DATA" -eq 1 ]; then
    printf 'WARNING: Tier-2 --purge-data will PERMANENTLY delete Keychain vault keys, encrypted vaults, models, config, and TCC grants.\n'
    printf 'Proceed with full OwO Speak purge? [y/N]: '
  else
    printf 'Remove OwO Speak.app, CLI helpers, LaunchAgent, socket, and caches (keeping vaults & config)? [y/N]: '
  fi

  local reply=""
  read -r reply || true
  case "$reply" in
    y|Y|yes|YES) return 0 ;;
    *)
      printf 'Aborted.\n'
      exit 1
      ;;
  esac
}

# Preflight all target paths BEFORE any confirmation prompt, Keychain deletion, or mutation.
preflight_validate_all
confirm_uninstall

# Step 1: Stop app/daemon and unload LaunchAgent.
stop_runtime

# Step 2 (Tier-2): Crypto-shred macOS Keychain keys FIRST before deleting any vault data.
if [ "$PURGE_DATA" -eq 1 ]; then
  delete_keychain_key "$KEYCHAIN_SERVICE" "$KEYCHAIN_ACCOUNT_TRANSCRIPT"
  delete_keychain_key "$KEYCHAIN_SERVICE" "$KEYCHAIN_ACCOUNT_FEEDBACK"
fi

# Step 3 (Tier-1 & Tier-2): Remove LaunchAgent plist, app bundles, CLI helpers, socket, and caches.
remove_path "$HOME_DIR" "Library/LaunchAgents/${APP_BUNDLE_ID}.plist" "file"
remove_path "$APPLICATIONS_DIR" "OwO Speak.app" "dir"
remove_path "$HOME_DIR" "Applications/OwO Speak.app" "dir"
# Legacy $PATH cleanup for upgrades from pre-One-CLI installs (owo-speak now lives strictly inside OwO Speak.app/Contents/MacOS/).
remove_path "$HOME_DIR" ".local/bin/owo-speak" "cli"
remove_path "$HOME_DIR" ".local/bin/owo-fetch" "cli"
remove_path "$HOME_DIR" "Library/Application Support/owo/speak/control.sock" "file"
remove_path "$HOME_DIR" "Library/Caches/${APP_BUNDLE_ID}" "dir"
remove_path "$HOME_DIR" "Library/Caches/${XPC_BUNDLE_ID}" "dir"

# Step 4 (Tier-2): Remove encrypted vaults, XPC container/models, config overlays, preferences, saved state, and TCC grants.
if [ "$PURGE_DATA" -eq 1 ]; then
  remove_path "$HOME_DIR" "Library/Application Support/owo/speak" "dir"
  remove_path "$HOME_DIR" "Library/Containers/${XPC_BUNDLE_ID}" "dir"
  remove_path "$HOME_DIR" ".config/owo/speak.toml" "file"
  remove_path "$HOME_DIR" ".config/owo/speak.local.toml" "file"
  flush_preferences
  remove_path "$HOME_DIR" "Library/Preferences/${APP_BUNDLE_ID}.plist" "file"
  remove_path "$HOME_DIR" "Library/Saved Application State/${APP_BUNDLE_ID}.savedState" "dir"
  reset_tcc "$APP_BUNDLE_ID"
  reset_tcc "$XPC_BUNDLE_ID"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  printf 'Dry-run complete (no changes made).\n'
elif [ "$PURGE_DATA" -eq 1 ]; then
  printf 'OwO Speak Tier-2 uninstall and crypto-shred complete.\n'
else
  printf 'OwO Speak Tier-1 uninstall complete (vaults and config preserved).\n'
fi
