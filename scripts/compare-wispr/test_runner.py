"""Tests for the compare-wispr runner. No mic, Wispr or owod needed. Run: python3 -m unittest discover -s scripts/compare-wispr"""

import contextlib
import io
import json
import os
import plistlib
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
from datetime import datetime, timedelta, timezone
from pathlib import Path

import runner
import wispr

START = datetime(2026, 12, 15, 17, 14, 0, tzinfo=timezone.utc)


class FakeServices:
    """Stands in for owod, ffmpeg and Wispr. fail_at names a method that raises."""

    def __init__(self, auto_paste=True, speak_text="hello there world", wispr_text="hello their world", fail_at=None):
        self.auto_paste = auto_paste
        self.speak_text = speak_text
        self.wispr_text = wispr_text
        self.fail_at = fail_at
        self.calls = []
        self.recording = False

    def _call(self, name, *arguments):
        self.calls.append((name, *arguments))
        if self.fail_at == name:
            raise runner.RunnerError(f"{name} broke", self.fail_kind)

    fail_kind = "speak_error"

    def turn_auto_paste_off(self):
        self._call("turn_auto_paste_off")
        if not self.auto_paste:
            return None
        self.auto_paste = False
        return {"previous_auto_paste": True, "changed_rev": 10}

    def restore_auto_paste(self, saved):
        self._call("restore_auto_paste", saved)
        if isinstance(saved, dict) and saved.get("previous_auto_paste"):
            self.auto_paste = True

    def start_recorder(self, audio_path):
        self._call("start_recorder", audio_path)
        audio_path.write_bytes(b"RIFF")
        audio_path.chmod(0o644)  # ffmpeg writes with the default umask
        self.recording = True
        return 4242

    def stop_recorder(self, process_id):
        self._call("stop_recorder", process_id)
        self.recording = False

    def start_speak(self, mode):
        self._call("start_speak", mode)
        return {"state": "listening"}

    def cancel_speak(self, mode):
        self._call("cancel_speak", mode)

    def stop_speak(self, mode, started_at):
        self._call("stop_speak", mode, started_at)
        return {"id": "record-1", "kind": mode, "text": self.speak_text}

    def read_speak(self, mode, record_id):
        self._call("read_speak", mode, record_id)
        return {"id": record_id, "kind": mode, "text": self.speak_text, "duration_ms": 4000}

    def toggle_wispr(self, action):
        self._call("toggle_wispr", action)
        return {"action": action, "at": START.isoformat()}

    def read_wispr(self, since, until):
        self._call("read_wispr", since, until)
        if self.fail_at == "read_wispr_empty":
            raise wispr.NoEntryError("no Wispr History entry")
        return {"store": "flow.sqlite", "since": since.isoformat(), "until": until.isoformat(),
                "entries": [{"asrText": self.wispr_text, "formattedText": self.wispr_text.capitalize() + "."}]}

    def describe_environment(self):
        return {"mic_device": "MacBook Pro Microphone", "speak_version": "2.0.0 (abc1234)",
                "speak_commit": "abc1234", "wispr_version": "1.6.1834", "host": "test-host"}


class Clock:
    def __init__(self):
        self.moment = START

    def __call__(self):
        moment = self.moment
        self.moment += timedelta(seconds=5)
        return moment


class RunnerTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.compare_directory = Path(directory.name) / "compare"
        self.clock = Clock()

    def run_command(self, services, *arguments):
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.run(list(arguments), services, self.compare_directory, self.clock)

    def state_path(self):
        return self.compare_directory / runner.STATE_FILE_NAME

    def only_run_folder(self):
        folders = [path for path in self.compare_directory.iterdir() if path.is_dir()]
        self.assertEqual(len(folders), 1, folders)
        return folders[0]


class WordErrorRateTests(unittest.TestCase):
    def test_identical_text_scores_zero_ignoring_case_and_punctuation(self):
        self.assertEqual(runner.word_error_rate("Hello, there world.", "hello there WORLD"), 0.0)

    def test_one_substitution_in_four_words(self):
        self.assertEqual(runner.word_error_rate("one two three four", "one too three four"), 0.25)

    def test_insertions_and_deletions_count(self):
        self.assertEqual(runner.word_error_rate("a b c d", "a c d e f"), 0.75)

    def test_empty_reference(self):
        self.assertEqual(runner.word_error_rate("", ""), 0.0)
        self.assertIsNone(runner.word_error_rate("", "something"))

    def test_word_diff_marks_removed_and_added_words(self):
        self.assertEqual(runner.word_diff("hello there world", "hello their world"),
                         "hello [-there-] {+their+} world")

    def test_word_diff_of_equal_text_has_no_marks(self):
        self.assertEqual(runner.word_diff("same words", "Same words."), "same words")


class RenderIndexTests(unittest.TestCase):
    def make_run(self, **changes):
        run = {
            "mode": "dictation",
            "started_at": START.isoformat(),
            "stopped_at": (START + timedelta(seconds=65)).isoformat(),
            "environment": {"mic_device": "MacBook Pro Microphone", "speak_version": "2.0.0 (abc1234)",
                            "speak_commit": "abc1234", "wispr_version": "1.6.1834", "host": "test-host"},
            "speak_text": "hello there world",
            "wispr_text": "hello their world",
            "wispr_formatted_text": "Hello their world.",
            "files": ["audio.wav", "owo-speak-raw.json", "wispr-raw.json"],
            "errors": [],
        }
        run.update(changes)
        return run

    def test_index_has_every_field_the_ticket_names(self):
        index = runner.render_index(self.make_run())
        for expected in ["Mode | dictation", "2026-12-15T17:14:00+00:00", "Duration | 65.0 s",
                         "MacBook Pro Microphone",
                         "| OwO Speak version | 2.0.0 (abc1234) |\n| OwO Speak commit | abc1234 |\n| Wispr Flow version | 1.6.1834 |",
                         "Host | test-host", "| paste_source | wispr |", "[audio.wav](audio.wav)", "[owo-speak-raw.json](owo-speak-raw.json)",
                         "[wispr-raw.json](wispr-raw.json)", "| hello there world | hello their world |",
                         "hello [-their-] {+there+} world", "33.3%"]:
            self.assertIn(expected, index)
        self.assertNotIn("## Errors", index)

    def test_index_shows_not_captured_when_speak_commit_missing(self):
        environment = {"mic_device": "MacBook Pro Microphone", "speak_version": "2.0.0",
                       "wispr_version": "1.6.1834", "host": "test-host"}
        index = runner.render_index(self.make_run(environment=environment))
        self.assertIn("| OwO Speak version | 2.0.0 |\n| OwO Speak commit | (not captured) |", index)

    def test_local_time_is_shown(self):
        local_start = START.astimezone().strftime("%Y-%m-%d %H:%M:%S")
        self.assertIn(local_start, runner.render_index(self.make_run()))

    def test_empty_transcripts_show_empty_not_a_failure(self):
        index = runner.render_index(self.make_run(speak_text="", wispr_text="", wispr_formatted_text=""))
        self.assertIn("| (empty) | (empty) |", index)
        self.assertIn("0.0%", index)

    def test_table_cells_escape_pipes_and_newlines(self):
        index = runner.render_index(self.make_run(speak_text="a | b\nc"))
        self.assertIn("a \\| b<br>c", index)

    def test_errors_and_missing_transcripts_are_listed(self):
        index = runner.render_index(self.make_run(stopped_at=None, speak_text=None, wispr_text=None,
                                                  wispr_formatted_text=None, files=[],
                                                  errors=["start Wispr: shortcut_not_usable: no shortcut"]))
        self.assertIn("## Errors", index)
        self.assertIn("start Wispr: shortcut_not_usable: no shortcut", index)
        self.assertIn("(not captured)", index)
        self.assertIn("Word error rate | n/a", index)


class RunStateTests(RunnerTestCase):
    def test_start_then_stop_writes_a_complete_folder(self):
        services = FakeServices()
        self.assertEqual(self.run_command(services, "start", "dictation"), 0)
        folder = self.only_run_folder()
        self.assertEqual(folder.name, "20261215T171400Z-dictation")
        self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
        self.assertTrue(self.state_path().is_file())
        self.assertFalse(services.auto_paste)
        self.assertTrue(services.recording)

        self.assertEqual(self.run_command(services, "stop"), 0)
        self.assertFalse(self.state_path().exists())
        self.assertTrue(services.auto_paste)
        self.assertFalse(services.recording)
        speak_raw = json.loads((folder / "owo-speak-raw.json").read_text())
        self.assertEqual(speak_raw["text"], "hello there world")
        wispr_raw = json.loads((folder / "wispr-raw.json").read_text())
        self.assertEqual(wispr_raw["entries"][0]["asrText"], "hello their world")
        index = (folder / "index.md").read_text()
        self.assertIn("hello [-their-] {+there+} world", index)
        self.assertNotIn("## Errors", index)
        self.assertEqual({path.name: stat.S_IMODE(path.stat().st_mode) for path in folder.iterdir()},
                         {name: 0o600 for name in ["audio.wav", "owo-speak-raw.json", "wispr-raw.json", "index.md"]})

    def test_start_order_and_stop_order(self):
        services = FakeServices()
        self.run_command(services, "start", "meeting")
        self.run_command(services, "stop")
        names = [call[0] for call in services.calls]
        self.assertEqual(names, ["turn_auto_paste_off", "start_recorder", "start_speak", "toggle_wispr",
                                 "toggle_wispr", "stop_recorder", "stop_speak", "read_speak", "restore_auto_paste",
                                 "read_wispr"])
        self.assertIn(("restore_auto_paste", {"previous_auto_paste": True, "changed_rev": 10}), services.calls)
        self.assertIn(("start_speak", "meeting"), services.calls)
        self.assertIn(("read_speak", "meeting", "record-1"), services.calls)

    def test_wispr_read_window_opens_before_start(self):
        services = FakeServices()
        self.run_command(services, "start", "dictation")
        self.run_command(services, "stop")
        since, until = next(call[1:] for call in services.calls if call[0] == "read_wispr")
        self.assertEqual(since, START - timedelta(seconds=runner.WISPR_WINDOW_LEAD_SECONDS))
        self.assertGreater(until, START)

    def test_auto_paste_already_off_stays_off(self):
        services = FakeServices(auto_paste=False)
        self.run_command(services, "start", "dictation")
        self.run_command(services, "stop")
        self.assertFalse(services.auto_paste)

    def test_toggle_starts_dictation_then_stops(self):
        services = FakeServices()
        self.assertEqual(self.run_command(services, "toggle"), 0)
        self.assertIn(("start_speak", "dictation"), services.calls)
        self.assertTrue(self.state_path().is_file())
        self.assertEqual(self.run_command(services, "toggle"), 0)
        self.assertFalse(self.state_path().exists())
        self.assertTrue((self.only_run_folder() / "index.md").is_file())

    def run_with_output(self, services, *arguments):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = runner.run(list(arguments), services, self.compare_directory, self.clock)
        return exit_code, json.loads(stdout.getvalue())

    def test_stop_with_no_run_exits_3_and_touches_nothing(self):
        services = FakeServices()
        exit_code, output = self.run_with_output(services, "stop")
        self.assertEqual(exit_code, runner.EXIT_NO_ACTIVE_RUN)
        self.assertEqual(exit_code, 3)
        self.assertFalse(output["active"])
        self.assertEqual(services.calls, [])
        self.assertFalse(self.compare_directory.exists())

    def test_start_while_running_is_a_no_op_that_exits_0(self):
        services = FakeServices()
        self.run_command(services, "start", "dictation")
        calls_before = list(services.calls)
        exit_code, output = self.run_with_output(services, "start", "meeting")
        self.assertEqual(exit_code, 0)
        self.assertTrue(output["already_running"])
        self.assertEqual(output["mode"], "dictation")
        self.assertEqual(services.calls, calls_before)
        self.assertTrue(services.recording)
        self.assertTrue(self.state_path().is_file())
        self.only_run_folder()

    def test_start_without_mode_starts_dictation(self):
        services = FakeServices()
        self.assertEqual(self.run_command(services, "start"), 0)
        self.assertIn(("start_speak", "dictation"), services.calls)

    def test_status_exits_0_when_active_and_3_when_not_without_side_effects(self):
        services = FakeServices()
        exit_code, output = self.run_with_output(services, "status")
        self.assertEqual((exit_code, output), (3, {"active": False}))
        self.assertFalse(self.compare_directory.exists())
        self.run_command(services, "start", "meeting")
        calls_before = list(services.calls)
        exit_code, output = self.run_with_output(services, "status")
        self.assertEqual(exit_code, 0)
        self.assertEqual(output["mode"], "meeting")
        self.assertEqual(services.calls, calls_before)

    def test_status_with_a_corrupt_state_file_is_an_error(self):
        self.compare_directory.mkdir(parents=True)
        self.state_path().write_text("{not json")
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(self.run_command(FakeServices(), "status"), 1)
        self.assertEqual(json.loads(stderr.getvalue())["kind"], "state_corrupt")

    def test_bad_arguments_are_json_errors(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(self.run_command(FakeServices(), "start", "podcast"), 1)
        self.assertEqual(json.loads(stderr.getvalue())["kind"], "bad_arguments")


class FailureCleanupTests(RunnerTestCase):
    def assert_cleaned_up_after_failed_start(self, services, error_text):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(self.run_command(services, "start", "dictation"), 1)
        self.assertFalse(services.recording, "ffmpeg left running")
        self.assertTrue(services.auto_paste, "auto-paste left off")
        self.assertFalse(self.state_path().exists())
        index = (self.only_run_folder() / "index.md").read_text()
        self.assertIn("## Errors", index)
        self.assertIn(error_text, index)
        return [call[0] for call in services.calls]

    def test_wispr_start_failure_undoes_speak_recorder_and_auto_paste(self):
        names = self.assert_cleaned_up_after_failed_start(FakeServices(fail_at="toggle_wispr"), "toggle_wispr broke")
        self.assertIn("cancel_speak", names)
        self.assertIn("stop_recorder", names)

    def test_speak_start_failure_stops_recorder_and_still_cancels_speak(self):
        names = self.assert_cleaned_up_after_failed_start(FakeServices(fail_at="start_speak"), "start_speak broke")
        self.assertIn("cancel_speak", names)  # an errored start may still have started Speak
        self.assertNotIn("toggle_wispr", names)

    def test_recorder_failure_restores_auto_paste(self):
        names = self.assert_cleaned_up_after_failed_start(FakeServices(fail_at="start_recorder"),
                                                          "start_recorder broke")
        self.assertNotIn("stop_recorder", names)

    def test_stop_failure_still_finishes_every_step(self):
        services = FakeServices()
        self.run_command(services, "start", "dictation")
        services.fail_at = "stop_speak"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_command(services, "stop"), 1)
        self.assertFalse(services.recording)
        self.assertTrue(services.auto_paste)
        self.assertFalse(self.state_path().exists())
        folder = self.only_run_folder()
        self.assertTrue((folder / "wispr-raw.json").is_file())
        index = (folder / "index.md").read_text()
        self.assertIn("stop_speak broke", index)
        self.assertIn("(not captured)", index)

    def test_no_wispr_entry_is_an_error_with_speak_output_kept(self):
        services = FakeServices()
        self.run_command(services, "start", "dictation")
        services.fail_at = "read_wispr_empty"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_command(services, "stop"), 1)
        folder = self.only_run_folder()
        self.assertEqual(json.loads((folder / "wispr-raw.json").read_text())["kind"], "no_entry_in_window")
        self.assertEqual(json.loads((folder / "owo-speak-raw.json").read_text())["text"], "hello there world")
        self.assertIn("no_entry_in_window", (folder / "index.md").read_text())

    def test_failed_auto_paste_restore_is_reported(self):
        services = FakeServices()
        self.run_command(services, "start", "dictation")
        services.fail_at = "restore_auto_paste"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_command(services, "stop"), 1)
        self.assertIn("restore Speak auto-paste", (self.only_run_folder() / "index.md").read_text())

    def test_auto_paste_stays_off_while_speak_is_still_transcribing(self):
        services = FakeServices()
        self.run_command(services, "start", "dictation")
        services.fail_at, services.fail_kind = "stop_speak", "speak_still_busy"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_command(services, "stop"), 1)
        self.assertNotIn("restore_auto_paste", [call[0] for call in services.calls])
        self.assertIn("turn Auto-Paste back on", (self.only_run_folder() / "index.md").read_text())

    def test_legacy_run_state_with_undo_batch_warns_instead_of_silently_skipping_restore(self):
        services = FakeServices()
        self.compare_directory.mkdir(parents=True)
        folder = self.compare_directory / "20261215T171400Z-dictation"
        folder.mkdir(mode=0o700)
        runner.write_json(self.state_path(), {
            "folder": str(folder),
            "mode": "dictation",
            "started_at": START.isoformat(),
            "environment": services.describe_environment(),
            "auto_paste_undo_batch": "compare-wispr-legacy",
            "recorder_pid": None,
            "speak_started": False,
            "wispr_started": False,
        })
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_command(services, "stop"), 1)
        self.assertNotIn("restore_auto_paste", [call[0] for call in services.calls])
        self.assertIn("older runner", (folder / "index.md").read_text())

    def test_failed_output_write_never_leaves_a_state_that_toggles_wispr_again(self):
        services = FakeServices()
        self.run_command(services, "start", "dictation")
        folder = self.only_run_folder()
        original_read_wispr = services.read_wispr

        def read_wispr_then_lose_folder(since, until):
            result = original_read_wispr(since, until)
            for path in folder.iterdir():
                path.unlink()
            folder.rmdir()
            return result

        services.read_wispr = read_wispr_then_lose_folder
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_command(services, "stop"), 1)
        wispr_toggles = [call for call in services.calls if call[0] == "toggle_wispr"]
        self.assertFalse(self.state_path().exists())
        self.assertEqual(self.run_command(services, "stop"), runner.EXIT_NO_ACTIVE_RUN)
        self.assertEqual([call for call in services.calls if call[0] == "toggle_wispr"], wispr_toggles)
        self.assertTrue(services.auto_paste)



class ScriptedSpeak(runner.LiveServices):
    """LiveServices with owod replaced by scripted speak_action replies."""

    def __init__(self, replies):
        super().__init__()
        self.replies = replies
        self.actions = []

    def speak_action(self, action, arguments=None, timeout_seconds=10):
        self.actions.append((action, arguments))
        reply = self.replies[action].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class SlowSpeakStopTests(unittest.TestCase):
    def test_stop_returns_speaks_reply_when_it_fits_in_one_owod_call(self):
        speak = ScriptedSpeak({"dictation_stop": [{"id": "dict-1", "text": "hi"}]})
        self.assertEqual(speak.stop_speak("dictation", START)["id"], "dict-1")

    def test_stop_that_outlasts_owod_waits_for_speak_and_finds_the_new_record(self):
        started_ms = START.timestamp() * 1000
        speak = ScriptedSpeak({
            "meeting_stop": [runner.RunnerError("owod service.call failed: TIMEOUT", "owod_timeout")],
            "status": [{"state": "transcribing"}, {"state": "done"}],
            "meeting_list": [
                {"records": [{"id": "old", "created_at_ms": started_ms - 1}], "next_offset": 1},
                {"records": [{"id": "new", "created_at_ms": started_ms + 5000}]},
            ],
        })
        with unittest.mock.patch.object(runner.time, "sleep"):
            self.assertEqual(speak.stop_speak("meeting", START)["id"], "new")
        self.assertIn(("meeting_list", {"offset": 1}), speak.actions)

    def test_other_stop_errors_are_not_retried(self):
        speak = ScriptedSpeak({"dictation_stop": [runner.RunnerError("no active dictation", "owod_error")]})
        with self.assertRaises(runner.RunnerError):
            speak.stop_speak("dictation", START)
        self.assertEqual(speak.actions, [("dictation_stop", None)])


class OwoCliTransportTests(unittest.TestCase):
    def make_executable(self, path, body="#!/bin/sh\necho '{}'\n"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        path.chmod(0o755)
        return path

    @contextlib.contextmanager
    def patched_lookup(self, fake_home, which_result=None, owo_bin="", owo_home=""):
        with unittest.mock.patch.dict(os.environ, {"OWO_BIN": owo_bin, "OWO_HOME": owo_home}, clear=False), \
                unittest.mock.patch.object(runner.Path, "home", return_value=fake_home), \
                unittest.mock.patch.object(runner.shutil, "which", return_value=which_result):
            yield

    def test_resolve_owo_bin_honors_owo_bin_env_override_including_relative_path(self):
        with tempfile.TemporaryDirectory() as directory:
            custom_bin = self.make_executable(
                Path(directory) / "custom-owo",
                "#!/bin/sh\nprintf '{\"ok\": true}\\n'\n",
            )
            with unittest.mock.patch.dict(os.environ, {"OWO_BIN": str(custom_bin)}, clear=False):
                self.assertEqual(runner.resolve_owo_bin(), os.path.abspath(custom_bin))

            original_cwd = os.getcwd()
            try:
                os.chdir(directory)
                with unittest.mock.patch.dict(os.environ, {"OWO_BIN": "./custom-owo"}, clear=False):
                    resolved = runner.resolve_owo_bin()
                    self.assertTrue(os.path.isabs(resolved))
                    self.assertEqual(runner.owo_call(["speak", "status"]), {"ok": True})
            finally:
                os.chdir(original_cwd)

    def test_resolve_owo_bin_fails_closed_when_owo_bin_env_is_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "does-not-exist"
            non_exec = Path(directory) / "not-executable"
            non_exec.write_text("#!/bin/sh\n")
            non_exec.chmod(0o644)
            for bad_path in (missing, non_exec):
                with self.subTest(bad_path=bad_path.name), \
                        self.patched_lookup(Path(directory), which_result="/fake/bin/owo", owo_bin=str(bad_path)):
                    with self.assertRaises(runner.RunnerError) as context:
                        runner.resolve_owo_bin()
                self.assertEqual(context.exception.kind, "owo_missing")

    def test_resolve_owo_bin_falls_back_through_path_local_bin_and_owo_home(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_home = root / "home"
            local_bin = fake_home / ".local" / "bin" / "owo"
            release_bin = fake_home / ".owo" / "global" / "releases" / "current" / "owo"

            with self.patched_lookup(fake_home, which_result="/fake/bin/owo"):
                self.assertEqual(runner.resolve_owo_bin(), "/fake/bin/owo")

            self.make_executable(release_bin)
            with self.patched_lookup(fake_home, owo_home="   "):
                self.assertEqual(runner.resolve_owo_bin(), os.path.abspath(release_bin))

            custom_owo_home = root / "custom-owo-home"
            custom_release_bin = self.make_executable(
                custom_owo_home / "global" / "releases" / "current" / "owo"
            )
            with self.patched_lookup(fake_home, owo_home=str(custom_owo_home)):
                self.assertEqual(runner.resolve_owo_bin(), os.path.abspath(custom_release_bin))

            self.make_executable(local_bin)
            with self.patched_lookup(fake_home):
                self.assertEqual(runner.resolve_owo_bin(), os.path.abspath(local_bin))

    def test_resolve_owo_bin_raises_owo_missing_when_absent_everywhere(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.patched_lookup(Path(directory) / "empty-home"):
                with self.assertRaises(runner.RunnerError) as context:
                    runner.resolve_owo_bin()
            self.assertEqual(context.exception.kind, "owo_missing")

    def test_owo_call_parses_json_stdout_from_real_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_owo = self.make_executable(
                Path(directory) / "owo",
                "#!/bin/sh\nprintf '{\"state\": \"idle\", \"argv\": \"%s\"}\\n' \"$*\"\n",
            )
            with unittest.mock.patch.dict(os.environ, {"OWO_BIN": str(fake_owo)}, clear=False):
                result = runner.owo_call(["speak", "status"])
            self.assertEqual(result, {"state": "idle", "argv": "speak status"})

    def test_owo_call_error_and_timeout_classification_matrix(self):
        cases = [
            (
                "owod_timeout_code",
                subprocess.CompletedProcess(
                    ["/fake/owo"], 1, stdout="", stderr="Error: RPC call failed.\nCause: TIMEOUT: exceeded 30000ms\n"
                ),
                "owod_timeout",
            ),
            (
                "io_timed_out",
                subprocess.CompletedProcess(
                    ["/fake/owo"], 1, stdout="", stderr="Error: RPC call failed.\nCause: I/O error: timed out\n"
                ),
                "owod_timeout",
            ),
            (
                "whitespace_stderr_timeout_on_stdout",
                subprocess.CompletedProcess(
                    ["/fake/owo"], 1, stdout="Cause: TIMEOUT: slow stop\n", stderr="  \n"
                ),
                "owod_timeout",
            ),
            ("subprocess_timeout_expired", subprocess.TimeoutExpired(["/fake/owo"], 35), "owod_timeout"),
            (
                "lowercase_timeout_in_arg_error_is_not_owod_timeout",
                subprocess.CompletedProcess(
                    ["/fake/owo"], 1, stdout="", stderr="Error: Invalid CLI argument.\nCause: unknown flag timeout\n"
                ),
                "owod_error",
            ),
            (
                "service_offline",
                subprocess.CompletedProcess(["/fake/owo"], 1, stdout="", stderr="Error: Service 'speak' is offline.\n"),
                "owod_error",
            ),
            (
                "non_json_stdout",
                subprocess.CompletedProcess(["/fake/owo"], 0, stdout="not-json\n", stderr=""),
                "owod_error",
            ),
            (
                "non_dict_json_stdout",
                subprocess.CompletedProcess(["/fake/owo"], 0, stdout="[]\n", stderr=""),
                "owod_error",
            ),
            ("os_error", OSError("exec format error"), "owod_error"),
        ]
        with unittest.mock.patch.object(runner, "resolve_owo_bin", return_value="/fake/owo"):
            for name, outcome, expected_kind in cases:
                with self.subTest(case=name):
                    patch_kwargs = {"side_effect": outcome} if isinstance(outcome, Exception) else {"return_value": outcome}
                    with unittest.mock.patch.object(runner.subprocess, "run", **patch_kwargs):
                        with self.assertRaises(runner.RunnerError) as context:
                            runner.owo_call(["speak", "dictation_stop"], timeout_seconds=35)
                    self.assertEqual(context.exception.kind, expected_kind)

    def test_stop_speak_recovers_from_owo_cli_timeout_stderr(self):
        started_ms = START.timestamp() * 1000
        completed = [
            subprocess.CompletedProcess(
                ["/fake/owo", "speak", "dictation_stop"],
                1,
                stdout="",
                stderr="Error: RPC call failed.\nCause: TIMEOUT: service call timed out\nFix: Retry.\n",
            ),
            subprocess.CompletedProcess(["/fake/owo", "speak", "status"], 0, stdout='{"state": "transcribing"}\n', stderr=""),
            subprocess.CompletedProcess(["/fake/owo", "speak", "status"], 0, stdout='{"state": "idle"}\n', stderr=""),
            subprocess.CompletedProcess(
                ["/fake/owo", "speak", "dictation_list"],
                0,
                stdout=json.dumps({"records": [{"id": "dict-after", "created_at_ms": started_ms + 1000}]}),
                stderr="",
            ),
        ]
        with unittest.mock.patch.object(runner, "resolve_owo_bin", return_value="/fake/owo"), \
                unittest.mock.patch.object(runner.subprocess, "run", side_effect=completed), \
                unittest.mock.patch.object(runner.time, "sleep"):
            record = runner.LiveServices().stop_speak("dictation", START)
        self.assertEqual(record["id"], "dict-after")

    def test_speak_action_passes_json_arguments_and_timeout_budget(self):
        with unittest.mock.patch.object(runner, "owo_call", return_value={"state": "idle"}) as owo_call:
            services = runner.LiveServices()
            services.speak_action("status")
            services.speak_action("meeting_start", {"title": "compare-wispr"})
            services.speak_action("dictation_stop", timeout_seconds=runner.OWOD_MAX_CALL_SECONDS)
        self.assertEqual(owo_call.call_args_list, [
            unittest.mock.call(["speak", "status"], timeout_seconds=15),
            unittest.mock.call(["speak", "meeting_start", "--json", '{"title": "compare-wispr"}'], timeout_seconds=15),
            unittest.mock.call(["speak", "dictation_stop"], timeout_seconds=35),
        ])


class AutoPasteOwoCliTests(unittest.TestCase):
    def test_unset_auto_paste_defaults_to_true_turns_off_and_restores(self):
        replies = [
            {"config_rev": 527, "found": False, "key": "speak.auto_paste", "value": None},
            {"config_rev": 528, "changed_keys": ["speak.auto_paste"], "no_op": False},
            {"config_rev": 528, "found": True, "key": "speak.auto_paste", "value": False},
            {"config_rev": 529, "changed_keys": ["speak.auto_paste"], "no_op": False},
        ]
        with unittest.mock.patch.object(runner, "owo_call", side_effect=replies) as owo_call:
            services = runner.LiveServices()
            saved = services.turn_auto_paste_off()
            services.restore_auto_paste(saved)
        self.assertEqual(saved, {"previous_auto_paste": True, "changed_rev": 528})
        self.assertEqual(owo_call.call_args_list, [
            unittest.mock.call(["config", "get", "speak.auto_paste"]),
            unittest.mock.call(["config", "set", "speak.auto_paste=false"]),
            unittest.mock.call(["config", "get", "speak.auto_paste"]),
            unittest.mock.call(["config", "set", "speak.auto_paste=true"]),
        ])

    def test_explicit_true_restores_even_after_unrelated_config_rev_bump(self):
        replies = [
            {"config_rev": 10, "found": True, "key": "speak.auto_paste", "value": True},
            {"config_rev": 11, "changed_keys": ["speak.auto_paste"], "no_op": False},
            {"config_rev": 15, "found": True, "key": "speak.auto_paste", "value": False},
            {"config_rev": 16, "changed_keys": ["speak.auto_paste"], "no_op": False},
        ]
        with unittest.mock.patch.object(runner, "owo_call", side_effect=replies) as owo_call:
            services = runner.LiveServices()
            saved = services.turn_auto_paste_off()
            services.restore_auto_paste(saved)
        self.assertEqual(saved, {"previous_auto_paste": True, "changed_rev": 11})
        self.assertEqual(owo_call.call_args_list[-1], unittest.mock.call(["config", "set", "speak.auto_paste=true"]))

    def test_already_false_auto_paste_skips_set_and_restore(self):
        with unittest.mock.patch.object(
            runner,
            "owo_call",
            return_value={"config_rev": 20, "found": True, "key": "speak.auto_paste", "value": False},
        ) as owo_call:
            services = runner.LiveServices()
            saved = services.turn_auto_paste_off()
            services.restore_auto_paste(saved)
        self.assertIsNone(saved)
        self.assertEqual(owo_call.call_args_list, [unittest.mock.call(["config", "get", "speak.auto_paste"])])

    def test_mid_run_user_change_to_true_skips_restore(self):
        replies = [
            {"config_rev": 30, "found": True, "key": "speak.auto_paste", "value": True},
            {"config_rev": 31, "changed_keys": ["speak.auto_paste"], "no_op": False},
            {"config_rev": 32, "found": True, "key": "speak.auto_paste", "value": True},
        ]
        with unittest.mock.patch.object(runner, "owo_call", side_effect=replies) as owo_call:
            services = runner.LiveServices()
            saved = services.turn_auto_paste_off()
            services.restore_auto_paste(saved)
        self.assertEqual(owo_call.call_args_list, [
            unittest.mock.call(["config", "get", "speak.auto_paste"]),
            unittest.mock.call(["config", "set", "speak.auto_paste=false"]),
            unittest.mock.call(["config", "get", "speak.auto_paste"]),
        ])

    def test_config_get_missing_found_bool_fails_closed(self):
        with unittest.mock.patch.object(runner, "owo_call", return_value={"config_rev": 40}):
            with self.assertRaises(runner.RunnerError) as context:
                runner.LiveServices().turn_auto_paste_off()
        self.assertEqual(context.exception.kind, "owod_error")


class ShellStatusTests(unittest.TestCase):
    """`compare-wispr status` is answered in sh, so OwO Macros' 100 ms timeout on every ⌘O never fires."""

    entry_point = Path(__file__).resolve().parent / "compare-wispr"

    def run_status(self, home, extra_environment=None):
        started = time.perf_counter()
        result = subprocess.run([str(self.entry_point), "status"], capture_output=True, text=True,
                                env={"HOME": str(home), "PATH": "/usr/bin:/bin", **(extra_environment or {})})
        return result, time.perf_counter() - started

    def python_state_path(self, environment):
        """Where run_state.py puts run.json under this environment, from a fresh interpreter."""
        result = subprocess.run(
            [sys.executable, "-B", "-c", "import run_state; print(run_state.COMPARE_DIRECTORY / run_state.STATE_FILE_NAME)"],
            capture_output=True, text=True, cwd=Path(__file__).resolve().parent, env=environment, check=True)
        return Path(result.stdout.strip())

    def test_status_follows_the_state_file_run_state_py_uses(self):
        with tempfile.TemporaryDirectory() as home:
            result, _seconds = self.run_status(home)
            self.assertEqual((result.returncode, json.loads(result.stdout)), (3, {"active": False}))
            state_path = self.python_state_path({"HOME": home})
            self.assertEqual(state_path, Path(home) / "Documents" / "owo-compare" / "run.json")
            state_path.parent.mkdir(parents=True)
            state_path.write_text("{}")
            result, _seconds = self.run_status(home)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["active"])
            self.assertEqual(sorted(path.name for path in state_path.parent.iterdir()), ["run.json"])

    def test_owo_compare_dir_overrides_the_root_for_sh_and_python(self):
        with tempfile.TemporaryDirectory() as home:
            override = Path(home) / "elsewhere"
            self.assertEqual(self.python_state_path({"HOME": home, "OWO_COMPARE_DIR": str(override)}),
                             override / "run.json")
            override.mkdir()
            (override / "run.json").write_text("{}")
            result, _seconds = self.run_status(home, {"OWO_COMPARE_DIR": str(override)})
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_status_runs_in_under_20_ms(self):
        with tempfile.TemporaryDirectory() as home:
            fastest = min(self.run_status(home)[1] for _attempt in range(5))
        self.assertLess(fastest, 0.020, f"fastest of 5 status runs took {fastest * 1000:.1f} ms")


class BundleTests(unittest.TestCase):
    def test_bundle_app_ships_a_working_compare_wispr_where_owo_macros_looks(self):
        repository_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            fake_binary = Path(directory) / "fake-binary"
            fake_binary.write_text("#!/bin/sh\n")
            fake_binary.chmod(0o755)
            bundle_result = subprocess.run(
                ["bash", str(repository_root / "scripts" / "bundle-app.sh"), "--no-sign", str(fake_binary),
                 str(fake_binary), directory], capture_output=True, text=True)
            self.assertEqual(bundle_result.returncode, 0, bundle_result.stderr)
            entry_point = Path(directory) / "OwO Speak.app" / "Contents" / "Resources" / "scripts" / "compare-wispr"
            self.assertTrue(entry_point.is_file() and os.access(entry_point, os.X_OK))
            home = Path(directory) / "home"
            home.mkdir()
            environment = {**os.environ, "HOME": str(home)}
            for command in ("stop", "status"):
                result = subprocess.run([str(entry_point), command], capture_output=True, text=True, env=environment)
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertFalse(json.loads(result.stdout)["active"])
            self.assertEqual(list(entry_point.parent.rglob("__pycache__")), [])
            self.assertEqual(list(home.iterdir()), [], "stop and status with no run must not create files")

    def test_bundle_app_stamps_owo_build_commit_and_honors_env_override(self):
        repository_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            fake_binary = Path(directory) / "fake-binary"
            fake_binary.write_text("#!/bin/sh\n")
            fake_binary.chmod(0o755)
            out_override = Path(directory) / "override"
            out_override.mkdir()
            env_override = {**os.environ, "OWO_BUILD_COMMIT": "deadbee"}
            result = subprocess.run(
                ["bash", str(repository_root / "scripts" / "bundle-app.sh"), "--no-sign", str(fake_binary),
                 str(fake_binary), str(out_override)],
                capture_output=True, text=True, env=env_override,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(out_override / "OwO Speak.app" / "Contents" / "Info.plist", "rb") as plist_file:
                plist = plistlib.load(plist_file)
            self.assertEqual(plist.get("OwoBuildCommit"), "deadbee")
            self.assertEqual(plist.get("CFBundleShortVersionString"), "2.0.0")
            self.assertEqual(plist.get("CFBundleVersion"), "2.0.0")

            out_git = Path(directory) / "git-default"
            out_git.mkdir()
            env_git = {key: value for key, value in os.environ.items() if key != "OWO_BUILD_COMMIT"}
            result = subprocess.run(
                ["bash", str(repository_root / "scripts" / "bundle-app.sh"), "--no-sign", "--version", "2.1.0",
                 str(fake_binary), str(fake_binary), str(out_git)],
                capture_output=True, text=True, env=env_git,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(out_git / "OwO Speak.app" / "Contents" / "Info.plist", "rb") as plist_file:
                git_plist = plistlib.load(plist_file)
            expected_sha = subprocess.run(
                ["git", "-C", str(repository_root), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            dirty = bool(subprocess.run(
                ["git", "-C", str(repository_root), "status", "--porcelain"],
                capture_output=True, text=True, check=True,
            ).stdout.strip())
            expected_commit = f"{expected_sha}-dirty" if dirty else expected_sha
            self.assertEqual(git_plist.get("OwoBuildCommit"), expected_commit)
            self.assertEqual(git_plist.get("CFBundleShortVersionString"), "2.1.0")
            self.assertEqual(git_plist.get("CFBundleVersion"), "2.1.0")

    def test_build_release_app_stamps_owo_build_commit_before_lint_and_codesign(self):
        repository_root = Path(__file__).resolve().parents[2]
        release_script = (repository_root / "scripts" / "build-release-app.sh").read_text()
        self.assertIn("OWO_BUILD_COMMIT", release_script)
        self.assertIn("rev-parse --short HEAD", release_script)
        self.assertIn("status --porcelain", release_script)
        stamp_index = release_script.find('plutil -replace OwoBuildCommit -string "$BUILD_COMMIT" "$DEST_APP/Contents/Info.plist"')
        lint_index = release_script.find('plutil -lint "$DEST_APP/Contents/Info.plist"')
        sign_index = release_script.find('codesign "${APP_ARGS[@]}"')
        self.assertNotEqual(stamp_index, -1, "build-release-app.sh must stamp OwoBuildCommit into Info.plist")
        self.assertLess(stamp_index, lint_index, "OwoBuildCommit must be stamped before plutil -lint")
        self.assertLess(stamp_index, sign_index, "OwoBuildCommit must be stamped before codesign")
        resolve_index = release_script.find('BUILD_COMMIT="$(resolve_build_commit)"')
        mkdir_index = release_script.find('mkdir -p "$OUT_DIR"')
        self.assertNotEqual(resolve_index, -1)
        self.assertLess(resolve_index, mkdir_index, "resolve_build_commit must run before creating OUT_DIR")


class SpeakCommitMetadataTests(unittest.TestCase):
    def write_app_plist(self, app_path, entries):
        contents = app_path / "Contents"
        contents.mkdir(parents=True, exist_ok=True)
        with open(contents / "Info.plist", "wb") as plist_file:
            plistlib.dump(entries, plist_file)

    def test_format_speak_version_appends_commit_when_known_and_not_parenthesized(self):
        self.assertEqual(runner.format_speak_version("2.0.0", "73de7eb"), "2.0.0 (73de7eb)")
        self.assertEqual(runner.format_speak_version("2.0.0", "73de7eb-dirty"), "2.0.0 (73de7eb-dirty)")
        self.assertEqual(runner.format_speak_version("2.0.0", "unknown"), "2.0.0")
        self.assertEqual(runner.format_speak_version("2.0.0", ""), "2.0.0")
        self.assertEqual(runner.format_speak_version("2.0.0", None), "2.0.0")
        self.assertEqual(runner.format_speak_version("2.0.0 (73de7eb)", "73de7eb"), "2.0.0 (73de7eb)")
        self.assertEqual(
            runner.format_speak_version("unknown ([Errno 2] No such file)", "73de7eb"),
            "unknown ([Errno 2] No such file)",
        )

    def test_bundle_commit_reads_info_plist_and_handles_missing_key(self):
        with tempfile.TemporaryDirectory() as directory:
            stamped = Path(directory) / "Stamped.app"
            self.write_app_plist(stamped, {"CFBundleShortVersionString": "2.0.0", "OwoBuildCommit": "73de7eb-dirty"})
            self.assertEqual(runner.bundle_commit(stamped), "73de7eb-dirty")

            unstamped = Path(directory) / "Unstamped.app"
            self.write_app_plist(unstamped, {"CFBundleShortVersionString": "2.0.0"})
            self.assertEqual(runner.bundle_commit(unstamped), "unknown")

            explicit_unknown = Path(directory) / "Unknown.app"
            self.write_app_plist(explicit_unknown, {"CFBundleShortVersionString": "2.0.0", "OwoBuildCommit": "unknown"})
            self.assertEqual(
                runner.bundle_commit(explicit_unknown, fallback_dir=Path(__file__).resolve().parent),
                "unknown",
            )

            malformed = Path(directory) / "Malformed.app"
            (malformed / "Contents").mkdir(parents=True)
            (malformed / "Contents" / "Info.plist").write_text("<plist><dict><key>unclosed")
            self.assertEqual(runner.bundle_commit(malformed), "unknown")
            self.assertTrue(runner.bundle_version(malformed).startswith("unknown ("))

            non_dict = Path(directory) / "NonDict.app"
            (non_dict / "Contents").mkdir(parents=True)
            with open(non_dict / "Contents" / "Info.plist", "wb") as plist_file:
                plistlib.dump(["not", "a", "dict"], plist_file)
            self.assertEqual(runner.bundle_commit(non_dict), "unknown")
            self.assertEqual(runner.bundle_version(non_dict), "unknown")

    def test_bundle_commit_falls_back_to_git_checkout_when_bundle_missing_else_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_app = Path(directory) / "Missing.app"
            expected_sha = subprocess.run(
                ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            self.assertEqual(
                runner.bundle_commit(missing_app, fallback_dir=Path(__file__).resolve().parent),
                expected_sha,
            )
            self.assertEqual(runner.bundle_commit(missing_app, fallback_dir=Path(directory)), "unknown")

    def test_describe_environment_reads_stamped_bundle_and_keeps_unstamped_bundle_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            wispr_app = Path(directory) / "Wispr Flow.app"
            self.write_app_plist(wispr_app, {"CFBundleShortVersionString": "1.6.1869"})

            stamped = Path(directory) / "Stamped.app"
            self.write_app_plist(stamped, {"CFBundleShortVersionString": "2.0.0", "OwoBuildCommit": "73de7eb"})
            with unittest.mock.patch.object(runner, "SPEAK_APP_PATHS", (stamped,)), \
                    unittest.mock.patch.object(runner, "WISPR_APP_PATH", wispr_app), \
                    unittest.mock.patch.object(runner, "default_input_device", return_value="Test Mic"):
                environment = runner.LiveServices().describe_environment()
            self.assertEqual(environment["speak_version"], "2.0.0 (73de7eb)")
            self.assertEqual(environment["speak_commit"], "73de7eb")

            unstamped = Path(directory) / "Unstamped.app"
            self.write_app_plist(unstamped, {"CFBundleShortVersionString": "2.0.0"})
            with unittest.mock.patch.object(runner, "SPEAK_APP_PATHS", (unstamped,)), \
                    unittest.mock.patch.object(runner, "WISPR_APP_PATH", wispr_app), \
                    unittest.mock.patch.object(runner, "default_input_device", return_value="Test Mic"):
                environment = runner.LiveServices().describe_environment()
            self.assertEqual(environment["speak_version"], "2.0.0")
            self.assertEqual(environment["speak_commit"], "unknown")

            missing = Path(directory) / "Missing.app"
            expected_sha = subprocess.run(
                ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            with unittest.mock.patch.object(runner, "SPEAK_APP_PATHS", (missing,)), \
                    unittest.mock.patch.object(runner, "WISPR_APP_PATH", wispr_app), \
                    unittest.mock.patch.object(runner, "default_input_device", return_value="Test Mic"):
                environment = runner.LiveServices().describe_environment()
            self.assertEqual(environment["speak_commit"], expected_sha)


if __name__ == "__main__":
    unittest.main()
