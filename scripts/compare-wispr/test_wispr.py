"""Tests for the Wispr Flow adapter. Run: python3 -m unittest discover -s scripts/compare-wispr"""

import contextlib
import hashlib
import io
import json
import sqlite3
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import wispr

SCHEMA_PATH = Path(__file__).parent / "fixtures" / "history-schema-1.6.1834.sql"


def utc(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


class HistoryFixture:
    """A throwaway flow.sqlite built from the real Wispr History DDL, holding made-up dictations."""

    def __init__(self, directory):
        self.db_path = Path(directory) / "flow.sqlite"
        with sqlite3.connect(self.db_path) as connection:
            connection.executescript(SCHEMA_PATH.read_text())

    def add(self, entity_id, timestamp, asr_text="hello there", audio=None):
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "INSERT INTO History (transcriptEntityId, asrText, formattedText, timestamp, app, audio, status, numWords)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (entity_id, asr_text, asr_text.capitalize() + ".", timestamp, "com.apple.TextEdit", audio, "formatted", 2),
            )


class ReadEntriesTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.fixture = HistoryFixture(self.temporary_directory.name)
        self.since = utc("2026-12-15T16:00:00")
        self.until = utc("2026-12-15T16:01:00")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_one_entry_in_window_returns_every_field(self):
        self.fixture.add("before", "2026-12-15 15:59:59.999 +00:00")
        self.fixture.add("inside", "2026-12-15 16:00:30.500 +00:00", asr_text="testing one two", audio=b"OggS fake audio")
        self.fixture.add("after", "2026-12-15 16:01:00.001 +00:00")

        entries = wispr.read_entries(self.fixture.db_path, self.since, self.until)

        self.assertEqual([entry["transcriptEntityId"] for entry in entries], ["inside"])
        entry = entries[0]
        self.assertEqual(entry["asrText"], "testing one two")
        self.assertEqual(entry["formattedText"], "Testing one two.")
        self.assertEqual(entry["app"], "com.apple.TextEdit")
        self.assertEqual(entry["timestamp"], "2026-12-15 16:00:30.500 +00:00")
        self.assertEqual(entry["timestamp_utc"], "2026-12-15T16:00:30.500000+00:00")
        self.assertEqual(entry["audio"], {"bytes": 15, "sha256": hashlib.sha256(b"OggS fake audio").hexdigest()})
        self.assertIsNone(entry["screenshot"])
        self.assertIn("micDevice", entry)  # every column comes back, even empty ones
        json.dumps(entries)  # output must be JSON-serialisable

    def test_no_entry_in_window_is_an_error(self):
        self.fixture.add("before", "2026-12-15 15:00:00.000 +00:00")
        with self.assertRaises(wispr.NoEntryError):
            wispr.read_entries(self.fixture.db_path, self.since, self.until)

    def test_several_entries_come_back_oldest_first(self):
        self.fixture.add("second", "2026-12-15 16:00:40.000 +00:00")
        self.fixture.add("first", "2026-12-15 16:00:10.000 +00:00")
        entries = wispr.read_entries(self.fixture.db_path, self.since, self.until)
        self.assertEqual([entry["transcriptEntityId"] for entry in entries], ["first", "second"])

    def test_timestamp_with_other_offset_is_converted_to_utc(self):
        self.fixture.add("offset", "2026-12-15 08:00:30.000 -08:00")
        entries = wispr.read_entries(self.fixture.db_path, self.since, self.until)
        self.assertEqual([entry["transcriptEntityId"] for entry in entries], ["offset"])

    def test_unrecognised_timestamp_is_a_format_error(self):
        self.fixture.add("weird", "1765814430")
        with self.assertRaises(wispr.FormatError):
            wispr.read_entries(self.fixture.db_path, self.since, self.until)

    def test_missing_history_table_is_a_format_error(self):
        with sqlite3.connect(self.fixture.db_path) as connection:
            connection.execute("DROP TABLE History")
        with self.assertRaises(wispr.FormatError):
            wispr.read_entries(self.fixture.db_path, self.since, self.until)

    def test_missing_required_column_is_a_format_error(self):
        with sqlite3.connect(self.fixture.db_path) as connection:
            connection.execute("ALTER TABLE History RENAME COLUMN asrText TO rawText")
        with self.assertRaises(wispr.FormatError):
            wispr.read_entries(self.fixture.db_path, self.since, self.until)

    def test_missing_store_is_a_format_error(self):
        with self.assertRaises(wispr.FormatError):
            wispr.read_entries(Path(self.temporary_directory.name) / "nope.sqlite", self.since, self.until)

    def test_reading_never_writes_to_the_store(self):
        self.fixture.add("inside", "2026-12-15 16:00:30.000 +00:00")
        store_directory = Path(self.temporary_directory.name)
        before = {path.name: path.read_bytes() for path in store_directory.iterdir()}
        wispr.read_entries(self.fixture.db_path, self.since, self.until)
        after = {path.name: path.read_bytes() for path in store_directory.iterdir()}
        self.assertEqual(before, after)

    def test_wait_for_entries_gives_up_with_no_entry_error(self):
        with self.assertRaises(wispr.NoEntryError):
            wispr.wait_for_entries(self.fixture.db_path, self.since, self.until, wait_seconds=0)

    def test_wait_with_future_until_still_gives_up_after_wait_seconds(self):
        far_future = datetime.now(timezone.utc).replace(year=2100)
        started = time.monotonic()
        with self.assertRaises(wispr.NoEntryError):
            wispr.wait_for_entries(self.fixture.db_path, self.since, far_future, wait_seconds=0)
        self.assertLess(time.monotonic() - started, 5)


    def test_row_only_in_write_ahead_log_is_read(self):
        with sqlite3.connect(self.fixture.db_path) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
        writer = sqlite3.connect(self.fixture.db_path)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "INSERT INTO History (transcriptEntityId, asrText, formattedText, timestamp, app) VALUES (?, ?, ?, ?, ?)",
            ("wal-only", "fresh", "Fresh.", "2026-12-15 16:00:30.000 +00:00", "com.apple.TextEdit"),
        )
        writer.commit()
        try:
            self.assertTrue(self.fixture.db_path.with_name("flow.sqlite-wal").stat().st_size > 0)
            entries = wispr.read_entries(self.fixture.db_path, self.since, self.until)
        finally:
            writer.close()
        self.assertEqual([entry["transcriptEntityId"] for entry in entries], ["wal-only"])


class CommandLineTests(unittest.TestCase):
    def run_main(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = wispr.main(arguments)
        return exit_code, stdout.getvalue(), stderr.getvalue()

    def test_bad_time_is_a_json_error(self):
        exit_code, _, stderr = self.run_main(["read", "--since", "yesterday", "--until", "2026-12-15T16:00:00Z"])
        self.assertEqual(exit_code, 1)
        self.assertEqual(json.loads(stderr)["kind"], "bad_arguments")

    def test_time_without_offset_is_a_json_error(self):
        exit_code, _, stderr = self.run_main(["read", "--since", "2026-12-15T16:00:00", "--until", "2026-12-15T16:01:00Z"])
        self.assertEqual(exit_code, 1)
        self.assertEqual(json.loads(stderr)["kind"], "bad_arguments")

    def test_non_finite_wait_is_a_json_error(self):
        exit_code, _, stderr = self.run_main(
            ["read", "--since", "2026-12-15T16:00:00Z", "--until", "2026-12-15T16:01:00Z", "--wait-seconds", "nan"])
        self.assertEqual(exit_code, 1)
        self.assertEqual(json.loads(stderr)["kind"], "bad_arguments")

    def test_z_suffix_parses_on_every_python(self):
        self.assertEqual(wispr.parse_utc("2026-12-15T16:00:00Z"), utc("2026-12-15T16:00:00"))


class ShortcutTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        directory = Path(self.temporary_directory.name)
        self.adapter_config_path = directory / "wispr.json"
        self.wispr_config_path = directory / "config.json"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_configs(self, adapter_shortcut, wispr_shortcuts):
        if adapter_shortcut is not None:
            self.adapter_config_path.write_text(json.dumps({"hands_free_shortcut": adapter_shortcut}))
        self.wispr_config_path.write_text(json.dumps({"prefs": {"user": {"shortcuts": wispr_shortcuts}}}))

    def load(self):
        return wispr.load_hands_free_shortcut(self.adapter_config_path, self.wispr_config_path)

    def test_matching_shortcut_loads(self):
        self.write_configs("59+55+2", {"58+55+59+2": "dismiss", "2+55+59": "popo"})
        self.assertEqual(self.load(), ([2], [55, 59]))

    def test_unset_adapter_shortcut_uses_wispr_hands_free_binding_without_fn(self):
        self.write_configs(None, {"49+63": "popo", "47+55": "ptt", "49+55+58+59": "popo"})
        self.assertEqual(self.load(), ([49], [55, 58, 59]))

    def test_multi_key_shortcut_loads(self):
        self.write_configs("55+49+47", {"49+63": "popo", "47+49+55": "popo"})
        self.assertEqual(self.load(), ([47, 49], [55]))

    def test_unset_adapter_shortcut_uses_multi_key_hands_free_binding(self):
        self.write_configs(None, {"49+63": "popo", "47+49+55": "popo"})
        self.assertEqual(self.load(), ([47, 49], [55]))

    def test_unset_adapter_shortcut_with_only_fn_binding_refuses_and_says_how(self):
        self.write_configs(None, {"49+63": "popo", "47+55": "ptt"})
        with self.assertRaisesRegex(wispr.ShortcutError, "Hands-free mode"):
            self.load()

    def test_unset_adapter_shortcut_with_two_non_fn_bindings_refuses(self):
        self.write_configs(None, {"2+55+59": "popo", "49+55+58+59": "popo"})
        with self.assertRaisesRegex(wispr.ShortcutError, "more than one"):
            self.load()

    def test_fn_shortcut_refuses(self):
        self.write_configs("49+63", {"49+63": "popo"})
        with self.assertRaisesRegex(wispr.ShortcutError, "Fn"):
            self.load()

    def test_shortcut_not_matching_wispr_refuses(self):
        self.write_configs("2+55+59", {"49+63": "popo"})
        with self.assertRaisesRegex(wispr.ShortcutError, "does not match"):
            self.load()

    def test_wispr_without_hands_free_shortcut_refuses(self):
        self.write_configs("2+55+59", {"53": "dismiss"})
        with self.assertRaisesRegex(wispr.ShortcutError, "no hands-free shortcut"):
            self.load()

    def test_wispr_shortcuts_not_a_mapping_is_a_format_error(self):
        self.write_configs("2+55+59", ["2+55+59"])
        with self.assertRaises(wispr.FormatError):
            self.load()

    def test_shortcut_needs_at_least_one_non_modifier_key(self):
        self.write_configs("55+59", {"55+59": "popo"})
        with self.assertRaisesRegex(wispr.ShortcutError, "at least one non-modifier key"):
            self.load()

    def test_key_events_press_modifiers_then_key_then_release_in_reverse(self):
        command, control = 0x100000, 0x40000
        expected = [
            (55, True, command),
            (59, True, command | control),
            (2, True, command | control),
            (2, False, command | control),
            (59, False, command),
            (55, False, 0),
        ]
        self.assertEqual(wispr.key_events_for_shortcut(2, [55, 59]), expected)
        self.assertEqual(wispr.key_events_for_shortcut([2], [55, 59]), expected)

    def test_key_events_for_multi_key_chord(self):
        command = 0x100000
        self.assertEqual(
            wispr.key_events_for_shortcut([47, 49], [55]),
            [
                (55, True, command),
                (47, True, command),
                (49, True, command),
                (49, False, command),
                (47, False, command),
                (55, False, 0),
            ],
        )

    def test_key_events_for_multi_key_chord_without_modifiers(self):
        self.assertEqual(
            wispr.key_events_for_shortcut((47, 49), []),
            [
                (47, True, 0),
                (49, True, 0),
                (49, False, 0),
                (47, False, 0),
            ],
        )

    def test_key_events_rejects_empty_non_modifier_keys(self):
        with self.assertRaisesRegex(wispr.ShortcutError, "at least one non-modifier key"):
            wispr.key_events_for_shortcut([], [55])


if __name__ == "__main__":
    unittest.main()
