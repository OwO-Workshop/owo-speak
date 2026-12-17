#!/usr/bin/env python3
"""Wispr Flow adapter for side-by-side dictation comparison.

Commands (each prints one JSON object on stdout; on failure prints {"error", "kind"} on stderr and exits 1):

  wispr.py start                      toggle Wispr hands-free dictation on   -> {"action": "start", "at": <UTC ISO>}
  wispr.py stop                       toggle Wispr hands-free dictation off  -> {"action": "stop", "at": <UTC ISO>}
  wispr.py read --since T --until T [--wait-seconds N]
                                      -> {"store": <path>, "since", "until", "entries": [<History row>, ...]}

start and stop post the same toggle keypress: if Wispr is already in hands-free mode, start turns it off.
Errors: kind is one of shortcut_not_usable, wispr_not_running, no_entry_in_window, store_format_changed,
bad_arguments, wispr_error, unexpected.

Each entry holds every column of Wispr's History row (asrText, formattedText, app, timestamp, ...), plus
"timestamp_utc". BLOB columns (audio, screenshot, builtInAudio) come back as {"bytes", "sha256"}.
The store layout is written up in docs/wispr-flow-store.md. Never writes to Wispr's files.
"""

import argparse
import contextlib
import ctypes
import ctypes.util
import hashlib
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

WISPR_DIRECTORY = Path.home() / "Library" / "Application Support" / "Wispr Flow"
WISPR_STORE_PATH = WISPR_DIRECTORY / "flow.sqlite"
WISPR_CONFIG_PATH = WISPR_DIRECTORY / "config.json"
WISPR_PROCESS_NAME = "Wispr Flow"
WISPR_HANDS_FREE_ACTION = "popo"  # Wispr's internal name for the hands-free toggle; default binding is Fn+Space
ADAPTER_CONFIG_PATH = Path.home() / ".owo" / "products" / "speak" / "compare" / "wispr.json"

REQUIRED_HISTORY_COLUMNS = {"transcriptEntityId", "asrText", "formattedText", "timestamp", "app"}
WISPR_TIMESTAMP_FORMATS = ("%Y-%m-%d %H:%M:%S.%f %z", "%Y-%m-%d %H:%M:%S %z")
COPY_ATTEMPTS = 3
FN_KEY_CODE = 63
COMMAND_FLAG, SHIFT_FLAG, OPTION_FLAG, CONTROL_FLAG = 0x100000, 0x20000, 0x80000, 0x40000  # CGEventFlags
EVENT_FLAG_BY_MODIFIER_KEY_CODE = {
    54: COMMAND_FLAG, 55: COMMAND_FLAG,
    56: SHIFT_FLAG, 60: SHIFT_FLAG,
    58: OPTION_FLAG, 61: OPTION_FLAG,
    59: CONTROL_FLAG, 62: CONTROL_FLAG,
}
HID_EVENT_TAP = 0

HOW_TO_SET_SHORTCUT = (
    "In Wispr Flow open Settings > Shortcuts > Hands-free mode and add a shortcut without Fn, for example "
    "Control+Option+Command+Space. The adapter uses Wispr's one hands-free binding without Fn, read from "
    "prefs.user.shortcuts in {wispr_config}. To pick a binding yourself, write it to {path} as "
    "{{\"hands_free_shortcut\": \"<macOS key codes joined by '+'>\"}}, Wispr's own format, e.g. \"49+55+58+59\"."
)


class WisprError(Exception):
    kind = "wispr_error"


class ShortcutError(WisprError):
    kind = "shortcut_not_usable"


class NotRunningError(WisprError):
    kind = "wispr_not_running"


class NoEntryError(WisprError):
    kind = "no_entry_in_window"


class FormatError(WisprError):
    kind = "store_format_changed"


class ArgumentsError(WisprError):
    kind = "bad_arguments"


# ---- shortcut ----------------------------------------------------------------------------------


def parse_key_codes(shortcut_text):
    try:
        return sorted(int(part) for part in str(shortcut_text).split("+"))
    except ValueError as error:
        raise ShortcutError(f"shortcut {shortcut_text!r} is not key codes joined by '+': {error}") from error


def load_hands_free_shortcut(adapter_config_path=ADAPTER_CONFIG_PATH, wispr_config_path=WISPR_CONFIG_PATH):
    """Return ([non-modifier key codes], [modifier key codes]) for Wispr's hands-free toggle, or raise ShortcutError saying how to fix it."""
    how_to = HOW_TO_SET_SHORTCUT.format(path=adapter_config_path, wispr_config=wispr_config_path)
    try:
        adapter_shortcut = json.loads(Path(adapter_config_path).read_text()).get("hands_free_shortcut")
    except FileNotFoundError:
        adapter_shortcut = None
    except (OSError, ValueError, AttributeError) as error:
        raise ShortcutError(f"cannot read {adapter_config_path}: {error}. {how_to}") from error

    try:
        wispr_shortcuts = json.loads(Path(wispr_config_path).read_text())["prefs"]["user"]["shortcuts"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise FormatError(f"cannot read prefs.user.shortcuts from {wispr_config_path}: {error}") from error
    if not isinstance(wispr_shortcuts, dict):
        raise FormatError(f"prefs.user.shortcuts in {wispr_config_path} is no longer a key-codes-to-action mapping")
    wispr_bindings = [keys for keys, action in wispr_shortcuts.items() if action == WISPR_HANDS_FREE_ACTION]
    postable_bindings = [keys for keys in wispr_bindings if FN_KEY_CODE not in parse_key_codes(keys)]

    if not adapter_shortcut:
        if not postable_bindings:
            raise ShortcutError(f"Wispr has no hands-free shortcut without Fn (bindings: {wispr_bindings}). {how_to}")
        if len(postable_bindings) > 1:
            raise ShortcutError(f"Wispr has more than one hands-free shortcut without Fn {postable_bindings}. {how_to}")
        adapter_shortcut = postable_bindings[0]
    key_codes = parse_key_codes(adapter_shortcut)
    if FN_KEY_CODE in key_codes:
        raise ShortcutError(f"shortcut {adapter_shortcut} uses Fn, which can't be posted reliably. {how_to}")
    if not wispr_bindings:
        raise ShortcutError(f"Wispr has no hands-free shortcut bound. {how_to}")
    if key_codes not in [parse_key_codes(keys) for keys in wispr_bindings]:
        raise ShortcutError(
            f"shortcut {adapter_shortcut} does not match Wispr's hands-free binding {wispr_bindings}. {how_to}"
        )

    modifiers = [code for code in key_codes if code in EVENT_FLAG_BY_MODIFIER_KEY_CODE]
    other_keys = [code for code in key_codes if code not in EVENT_FLAG_BY_MODIFIER_KEY_CODE]
    if not other_keys:
        raise ShortcutError(f"shortcut {adapter_shortcut} must have at least one non-modifier key. {how_to}")
    return other_keys, modifiers


def key_events_for_shortcut(key_codes, modifier_key_codes):
    """(key code, is key down, flags) for a real-looking chord: modifiers down, keys down, keys up in reverse, modifiers up in reverse."""
    keys = [key_codes] if isinstance(key_codes, int) and not isinstance(key_codes, bool) else list(key_codes)
    if not keys:
        raise ShortcutError("shortcut must have at least one non-modifier key")
    held_flags = [0]
    for code in modifier_key_codes:
        held_flags.append(held_flags[-1] | EVENT_FLAG_BY_MODIFIER_KEY_CODE[code])
    all_flags = held_flags[-1]
    modifier_presses = [(code, True, flags) for code, flags in zip(modifier_key_codes, held_flags[1:])]
    key_presses = [(code, True, all_flags) for code in keys]
    key_releases = [(code, False, all_flags) for code in reversed(keys)]
    modifier_releases = [(code, False, flags) for code, flags in reversed(list(zip(modifier_key_codes, held_flags[:-1])))]
    return modifier_presses + key_presses + key_releases + modifier_releases


def post_key_events(key_events):
    """Post keyboard CGEvents to the HID tap. The calling app (terminal, owod) needs Accessibility access."""
    core_graphics_path = ctypes.util.find_library("CoreGraphics")
    core_foundation_path = ctypes.util.find_library("CoreFoundation")
    if not core_graphics_path or not core_foundation_path:
        raise WisprError("CoreGraphics not found; posting key events needs macOS")
    try:
        core_graphics = ctypes.CDLL(core_graphics_path)
        core_foundation = ctypes.CDLL(core_foundation_path)
    except OSError as error:
        raise WisprError(f"cannot load CoreGraphics: {error}") from error
    core_graphics.CGPreflightPostEventAccess.restype = ctypes.c_bool
    core_graphics.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
    core_graphics.CGEventCreateKeyboardEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool]
    core_graphics.CGEventSetFlags.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    core_graphics.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    core_foundation.CFRelease.argtypes = [ctypes.c_void_p]
    if not core_graphics.CGPreflightPostEventAccess():
        raise WisprError(
            "this process may not post key events. Give the app running it (your terminal, or owod) Accessibility "
            "access in System Settings > Privacy & Security > Accessibility, then restart that app."
        )
    for key_code, is_key_down, flags in key_events:
        event = core_graphics.CGEventCreateKeyboardEvent(None, key_code, is_key_down)
        if not event:
            raise WisprError(f"CGEventCreateKeyboardEvent failed for key code {key_code}")
        core_graphics.CGEventSetFlags(event, flags)
        core_graphics.CGEventPost(HID_EVENT_TAP, event)
        core_foundation.CFRelease(event)
        time.sleep(0.01)


def run_command(command):
    try:
        return subprocess.run(command, capture_output=True, text=True)
    except OSError as error:
        raise WisprError(f"cannot run {command[0]}: {error}") from error


def ensure_wispr_running():
    result = run_command(["pgrep", "-x", WISPR_PROCESS_NAME])
    if result.returncode != 0:
        raise NotRunningError(f"Wispr Flow is not running (pgrep -x {WISPR_PROCESS_NAME!r} found nothing). Open it first.")


def toggle_hands_free(action):
    """Post Wispr's hands-free shortcut once. start and stop are the same keypress; the name is for the log."""
    key_codes, modifiers = load_hands_free_shortcut()
    ensure_wispr_running()
    post_key_events(key_events_for_shortcut(key_codes, modifiers))
    return {"action": action, "at": datetime.now(timezone.utc).isoformat()}


# ---- history -----------------------------------------------------------------------------------


def parse_wispr_timestamp(text):
    for timestamp_format in WISPR_TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(str(text), timestamp_format).astimezone(timezone.utc)
        except ValueError:
            continue
    raise FormatError(f"History.timestamp {text!r} is not in a known format {WISPR_TIMESTAMP_FORMATS}")


def json_value(value):
    if isinstance(value, bytes):
        return {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    return value


def read_entries(store_path, since, until):
    """Return every History row whose timestamp is in [since, until] (aware datetimes), oldest first.

    Reads a private copy of the store and its WAL, so Wispr's files (even flow.sqlite-shm) are never opened for writing.
    """
    store_path = Path(store_path)
    if not store_path.is_file():
        raise FormatError(f"Wispr store {store_path} not found")
    last_error = None
    for _attempt in range(COPY_ATTEMPTS):  # a copy taken mid-checkpoint can be torn; a fresh copy fixes it
        try:
            return read_entries_from_copy(store_path, since, until)
        except sqlite3.DatabaseError as error:
            last_error = error
            time.sleep(0.2)
    raise FormatError(f"cannot read History from {store_path}: {last_error}") from last_error


def read_entries_from_copy(store_path, since, until):
    try:
        with tempfile.TemporaryDirectory() as copy_directory:
            copy_path = Path(copy_directory) / store_path.name
            write_ahead_log = store_path.with_name(store_path.name + "-wal")
            shutil.copy2(store_path, copy_path)
            if write_ahead_log.is_file():
                shutil.copy2(write_ahead_log, copy_path.with_name(copy_path.name + "-wal"))
            with contextlib.closing(sqlite3.connect(copy_path)) as connection:
                return select_window(connection, since, until)
    except OSError as error:
        raise WisprError(f"cannot copy Wispr store {store_path}: {error}") from error


def select_window(connection, since, until):
    columns = {row[1] for row in connection.execute("SELECT * FROM pragma_table_info('History')")}
    missing = REQUIRED_HISTORY_COLUMNS - columns
    if missing:
        raise FormatError(f"History table missing or changed: no column(s) {sorted(missing)}")
    # shortcut: parses every row's timestamp in Python; push the filter into SQL if History grows past ~100k rows.
    ids_in_window = [
        entity_id
        for entity_id, timestamp_text in connection.execute("SELECT transcriptEntityId, timestamp FROM History")
        if timestamp_text is not None and since <= parse_wispr_timestamp(timestamp_text) <= until
    ]
    if not ids_in_window:
        raise NoEntryError(f"no Wispr History entry between {since.isoformat()} and {until.isoformat()}")
    placeholders = ",".join("?" * len(ids_in_window))
    cursor = connection.execute(f"SELECT * FROM History WHERE transcriptEntityId IN ({placeholders})", ids_in_window)
    names = [description[0] for description in cursor.description]
    entries = [
        {**{name: json_value(value) for name, value in zip(names, row)},
         "timestamp_utc": parse_wispr_timestamp(row[names.index("timestamp")]).isoformat()}
        for row in cursor
    ]
    return sorted(entries, key=lambda entry: entry["timestamp_utc"])


def wait_for_entries(store_path, since, until, wait_seconds):
    """read_entries over [since, until + wait_seconds], polling for at most wait_seconds from now.

    Wispr writes the History row after it finishes transcribing, which can be a few seconds after stop.
    """
    window_end = until + timedelta(seconds=wait_seconds)
    give_up_at = time.monotonic() + wait_seconds
    while True:
        try:
            return read_entries(store_path, since, window_end)
        except NoEntryError:
            if time.monotonic() >= give_up_at:
                raise
            time.sleep(1)


# ---- command line ------------------------------------------------------------------------------


class JsonErrorArgumentParser(argparse.ArgumentParser):
    """Bad arguments raise ArgumentsError, so they come out as the same JSON error as everything else."""

    def error(self, message):
        raise ArgumentsError(message)


def parse_utc(text):
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))  # Python < 3.11 rejects a trailing Z
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not an ISO 8601 time: {text!r}") from error
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError(f"time {text!r} needs a UTC offset, e.g. 2026-12-15T16:00:00Z")
    return moment.astimezone(timezone.utc)


def parse_wait_seconds(text):
    try:
        seconds = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from error
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError(f"--wait-seconds must be a finite number >= 0, got {text!r}")
    return seconds


def main(arguments=None):
    parser = JsonErrorArgumentParser(description="Wispr Flow adapter (see module docstring).")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("start", help="start Wispr hands-free dictation")
    commands.add_parser("stop", help="stop Wispr hands-free dictation")
    read = commands.add_parser("read", help="print Wispr History entries in a time window as JSON")
    read.add_argument("--since", type=parse_utc, required=True, help="window start, ISO 8601 with offset")
    read.add_argument("--until", type=parse_utc, required=True, help="window end (the run's stop time)")
    read.add_argument("--wait-seconds", type=parse_wait_seconds, default=20,
                      help="extra time past --until to wait for Wispr's entry")

    try:
        options = parser.parse_args(arguments)
        if options.command == "read":
            entries = wait_for_entries(WISPR_STORE_PATH, options.since, options.until, options.wait_seconds)
            output = {"store": str(WISPR_STORE_PATH), "since": options.since.isoformat(),
                      "until": options.until.isoformat(), "entries": entries}
        else:
            output = toggle_hands_free(options.command)
    except WisprError as error:
        print(json.dumps({"error": str(error), "kind": error.kind}), file=sys.stderr)
        return 1
    except Exception as error:  # last resort: callers parse stderr as JSON, so never let a traceback out
        print(json.dumps({"error": f"{type(error).__name__}: {error}", "kind": "unexpected"}), file=sys.stderr)
        return 1
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
