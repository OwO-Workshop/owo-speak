"""compare-wispr runner: record one speech with OwO Speak and Wispr Flow at once, into one folder.

  compare-wispr start [dictation|meeting]  start ffmpeg (default mic), Speak and Wispr hands-free; Speak auto-paste
                                           off. Default dictation. With a run already active: does nothing, exits 0
  compare-wispr stop                       stop all three, restore auto-paste, write the run folder. No run: exit 3
  compare-wispr status                     exit 0 if a run is active, 3 if not; reads run.json only
  compare-wispr toggle                     stop if a run is live, else start dictation

Each run gets ~/Documents/owo-compare/<UTC timestamp>-<mode>/ (0700; $OWO_COMPARE_DIR overrides the root) holding audio.wav, ffmpeg.log,
owo-speak-raw.json, wispr-raw.json and index.md. Run state lives in run.json next to the run folders, so stop and
toggle work from a hotkey with no terminal open. Success prints one JSON object on stdout. Failure prints
{"error", "kind"} on stderr and exits 1, after stopping whatever had started and writing index.md with the error.

Both modes use Wispr's hands-free toggle (see wispr.py). Wispr's meeting recorder (⌥M) only opens a window that
needs a click to record, and its output (meetings/<uuid>/refined.ndjson) is not read by the adapter.
"""

import fcntl
import json
import os
import plistlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import xml.parsers.expat
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

import run_state
import wispr

COMPARE_DIRECTORY = run_state.COMPARE_DIRECTORY
STATE_FILE_NAME = run_state.STATE_FILE_NAME
EXIT_NO_ACTIVE_RUN = run_state.EXIT_NO_ACTIVE_RUN
read_state = run_state.read_state
LOCK_FILE_NAME = "run.lock"
MODES = ("dictation", "meeting")
PASTE_SOURCE = "wispr"  # Wispr always pastes and can't be told not to, so Speak's auto-paste is off for the run
WISPR_WINDOW_LEAD_SECONDS = 2  # Wispr stamps History.timestamp at its own start, a little before our toggle returns
WISPR_WAIT_SECONDS = 20
OWOD_MAX_CALL_SECONDS = 30  # owod caps service.call timeout_ms at 30000
SPEAK_TRANSCRIBE_WAIT_SECONDS = 600  # how long stop waits for a transcription that outlasts one owod call
SPEAK_BUSY_STATES = ("listening", "transcribing")
OWO_TIMEOUT_PATTERN = re.compile(r"\bTIMEOUT\b|(?i:timed out)")
FFMPEG_START_CHECK_SECONDS = 1.0
FFMPEG_STOP_TIMEOUT_SECONDS = 10
SPEAK_APP_PATHS = (Path("/Applications/OwO Speak.app"), Path.home() / "Applications" / "OwO Speak.app")
WISPR_APP_PATH = Path("/Applications/Wispr Flow.app")
RECOVERABLE_ERRORS = (wispr.WisprError, OSError, subprocess.SubprocessError, ValueError)


class RunnerError(wispr.WisprError):
    def __init__(self, message, kind="runner_error"):
        super().__init__(message)
        self.kind = kind


def error_kind(error):
    return getattr(error, "kind", type(error).__name__)


# ---- comparison --------------------------------------------------------------------------------


def words(text):
    return re.findall(r"[\w']+", text.lower())


def word_error_rate(reference, hypothesis):
    """Word-level edit distance over reference length. None when the reference is empty and the hypothesis isn't."""
    reference_words, hypothesis_words = words(reference), words(hypothesis)
    if not reference_words:
        return 0.0 if not hypothesis_words else None
    previous_row = list(range(len(hypothesis_words) + 1))
    for row_index, reference_word in enumerate(reference_words, start=1):
        current_row = [row_index]
        for column_index, hypothesis_word in enumerate(hypothesis_words, start=1):
            current_row.append(min(previous_row[column_index] + 1, current_row[column_index - 1] + 1,
                                   previous_row[column_index - 1] + (reference_word != hypothesis_word)))
        previous_row = current_row
    return previous_row[-1] / len(reference_words)


def word_diff(reference, hypothesis):
    """Normalised words, with [-word-] only in reference and {+word+} only in hypothesis."""
    reference_words, hypothesis_words = words(reference), words(hypothesis)
    pieces = []
    for operation, reference_start, reference_end, hypothesis_start, hypothesis_end in SequenceMatcher(
            a=reference_words, b=hypothesis_words, autojunk=False).get_opcodes():
        if operation == "equal":
            pieces.extend(reference_words[reference_start:reference_end])
            continue
        if reference_end > reference_start:
            pieces.append("[-" + " ".join(reference_words[reference_start:reference_end]) + "-]")
        if hypothesis_end > hypothesis_start:
            pieces.append("{+" + " ".join(hypothesis_words[hypothesis_start:hypothesis_end]) + "+}")
    return " ".join(pieces)


# ---- index.md ----------------------------------------------------------------------------------


def table_cell(text):
    if text is None:
        return "(not captured)"
    if not text.strip():
        return "(empty)"
    return text.replace("|", "\\|").replace("\n", "<br>")


def utc_and_local(iso_text):
    if not iso_text:
        return "n/a", "n/a"
    moment = datetime.fromisoformat(iso_text)
    return moment.isoformat(), moment.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def render_index(run):
    """Markdown summary of one run. run holds mode, started_at, stopped_at, environment, the three texts,
    files and errors."""
    start_utc, start_local = utc_and_local(run["started_at"])
    end_utc, end_local = utc_and_local(run["stopped_at"])
    duration = "n/a"
    if run["stopped_at"]:
        seconds = (datetime.fromisoformat(run["stopped_at"]) - datetime.fromisoformat(run["started_at"])).total_seconds()
        duration = f"{seconds:.1f} s"
    speak_text, wispr_text = run["speak_text"], run["wispr_text"]
    comparable = speak_text is not None and wispr_text is not None
    rate = word_error_rate(wispr_text, speak_text) if comparable else None
    rate_text = "n/a" if rate is None else f"{rate:.1%}"
    diff_text = (word_diff(wispr_text, speak_text) or "(empty)") if comparable else "n/a"
    environment = run["environment"]
    lines = [
        f"# compare-wispr {run['mode']} run",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Mode | {run['mode']} |",
        f"| Start (UTC) | {start_utc} |",
        f"| Start (local) | {start_local} |",
        f"| End (UTC) | {end_utc} |",
        f"| End (local) | {end_local} |",
        f"| Duration | {duration} |",
        f"| Mic device | {table_cell(environment.get('mic_device'))} |",
        f"| OwO Speak version | {table_cell(environment.get('speak_version'))} |",
        f"| OwO Speak commit | {table_cell(environment.get('speak_commit'))} |",
        f"| Wispr Flow version | {table_cell(environment.get('wispr_version'))} |",
        f"| Host | {table_cell(environment.get('host'))} |",
        f"| paste_source | {PASTE_SOURCE} |",
        f"| Word error rate | {rate_text} |",
        "",
        "Word error rate is OwO Speak measured against Wispr's raw `asrText`, after lowercasing and dropping punctuation.",
        "",
        "## Files",
        "",
        *([f"- [{name}]({name})" for name in run["files"]] or ["(none)"]),
        "",
        "## Transcripts",
        "",
        "| OwO Speak | Wispr Flow (asrText) |",
        "|---|---|",
        f"| {table_cell(speak_text)} | {table_cell(wispr_text)} |",
        "",
        f"Wispr formattedText: {table_cell(run['wispr_formatted_text'])}",
        "",
        "## Word diff",
        "",
        "`[-word-]` only in Wispr, `{+word+}` only in OwO Speak.",
        "",
        diff_text,
        "",
    ]
    if run["errors"]:
        lines += ["## Errors", "", *[f"- {error}" for error in run["errors"]], ""]
    return "\n".join(lines)


# ---- run state ---------------------------------------------------------------------------------


def write_json(path, value):
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(value, indent=2) + "\n")
    os.chmod(temporary_path, 0o600)
    temporary_path.replace(path)


def start_run(mode, services, compare_directory, now):
    if read_state(compare_directory) is not None:
        _exit_code, live_run = run_state.status(compare_directory)
        return {"action": "start", "already_running": True, **live_run}
    environment = services.describe_environment()  # before the clock: system_profiler can take seconds
    started_at = now()
    folder = compare_directory / f"{started_at:%Y%m%dT%H%M%SZ}-{mode}"
    try:
        folder.mkdir(mode=0o700)
    except FileExistsError as error:
        raise RunnerError(f"run folder {folder} already exists; wait a second and retry", "folder_exists") from error
    state = {"folder": str(folder), "mode": mode, "started_at": started_at.isoformat(), "environment": environment,
             "auto_paste_restore": None, "recorder_pid": None, "speak_started": False, "wispr_started": False}
    state_path = compare_directory / STATE_FILE_NAME

    def start_speak():
        state["speak_started"] = True  # a start that errors may still have started Speak, so cleanup cancels it
        write_json(state_path, state)
        services.start_speak(mode)

    steps = [
        ("save run state", lambda: None),
        ("turn Speak auto-paste off", lambda: state.update(auto_paste_restore=services.turn_auto_paste_off())),
        ("start ffmpeg", lambda: state.update(recorder_pid=services.start_recorder(folder / "audio.wav"))),
        ("start OwO Speak", start_speak),
        ("start Wispr", lambda: (services.toggle_wispr("start"), state.update(wispr_started=True))),
    ]
    for label, step in steps:
        try:
            step()
            write_json(state_path, state)
        except RECOVERABLE_ERRORS as error:
            message = f"{label}: {error_kind(error)}: {error}"
            index_path = finish_run(state, services, compare_directory, now, [message], completed=False)
            raise RunnerError(f"start failed ({message}); stopped what had started, see {index_path}",
                              error_kind(error)) from error
    return {"action": "start", "mode": mode, "folder": str(folder)}


def finish_run(state, services, compare_directory, now, errors, completed):
    """Stop everything the state says started, write the run folder, drop the state. Returns index.md's path.

    completed=False (a failed start) cancels Speak and skips reading results. The state goes as soon as everything
    is stopped, so a retry after a failed write can't press Wispr's toggle again and start it.
    """
    folder = Path(state["folder"])
    mode = state["mode"]
    stopped_at = now()
    speak_raw = wispr_raw = None

    def attempt(label, action):
        try:
            return action()
        except RECOVERABLE_ERRORS as error:
            errors.append(f"{label}: {error_kind(error)}: {error}")
            return error

    if state["wispr_started"]:
        attempt("stop Wispr", lambda: services.toggle_wispr("stop"))
    if state["recorder_pid"] is not None:
        attempt("stop ffmpeg", lambda: services.stop_recorder(state["recorder_pid"]))
    if state["speak_started"] and not completed:
        attempt("cancel OwO Speak", lambda: services.cancel_speak(mode))
    if state["speak_started"] and completed:
        speak_raw = attempt("stop OwO Speak",
                            lambda: services.stop_speak(mode, datetime.fromisoformat(state["started_at"])))
        if isinstance(speak_raw, dict) and speak_raw.get("id"):
            full_record = attempt("read OwO Speak record", lambda: services.read_speak(mode, speak_raw["id"]))
            speak_raw = full_record if isinstance(full_record, dict) else speak_raw
    speak_still_busy = error_kind(speak_raw) == "speak_still_busy"
    auto_paste_restore = state.get("auto_paste_restore")
    if auto_paste_restore and speak_still_busy:
        errors.append("restore Speak auto-paste: skipped, Speak is still transcribing and would paste into the "
                      "focused app; turn Auto-Paste back on in OwO Speak's settings once it finishes")
    elif auto_paste_restore:
        attempt("restore Speak auto-paste", lambda: services.restore_auto_paste(auto_paste_restore))
    elif state.get("auto_paste_undo_batch"):
        errors.append("restore Speak auto-paste: skipped, run.json came from an older runner; check Auto-Paste in "
                      "OwO Speak's settings")
    (compare_directory / STATE_FILE_NAME).unlink(missing_ok=True)
    if state["wispr_started"] and completed:
        since = datetime.fromisoformat(state["started_at"]) - timedelta(seconds=WISPR_WINDOW_LEAD_SECONDS)
        wispr_raw = attempt("read Wispr History", lambda: services.read_wispr(since, stopped_at))

    if completed:
        write_json(folder / "owo-speak-raw.json", as_raw_output(speak_raw))
        write_json(folder / "wispr-raw.json", as_raw_output(wispr_raw))
    wispr_entries = wispr_raw.get("entries", []) if isinstance(wispr_raw, dict) else None
    run = {
        "mode": mode,
        "started_at": state["started_at"],
        "stopped_at": stopped_at.isoformat(),
        "environment": state["environment"],
        "speak_text": speak_raw.get("text", "") if isinstance(speak_raw, dict) else None,
        "wispr_text": joined_field(wispr_entries, "asrText"),
        "wispr_formatted_text": joined_field(wispr_entries, "formattedText"),
        "files": [name for name in ("audio.wav", "ffmpeg.log", "owo-speak-raw.json", "wispr-raw.json")
                  if (folder / name).is_file()],
        "errors": errors,
    }
    index_path = folder / "index.md"
    index_path.write_text(render_index(run))
    for path in folder.iterdir():
        os.chmod(path, 0o600)  # ffmpeg writes audio.wav and ffmpeg.log with the default umask
    return index_path


def as_raw_output(result):
    if isinstance(result, Exception):
        return {"error": str(result), "kind": error_kind(result)}
    return result if result is not None else {"error": "not captured", "kind": "not_captured"}


def joined_field(entries, field):
    if entries is None:
        return None
    return " ".join(entry.get(field) or "" for entry in entries).strip()


def stop_run(services, compare_directory, now):
    state = read_state(compare_directory)
    if state is None:
        raise RunnerError("no compare run is live; start one with `compare-wispr start dictation`", "not_running")
    errors = []
    index_path = finish_run(state, services, compare_directory, now, errors, completed=True)
    if errors:
        raise RunnerError(f"stop finished with {len(errors)} error(s): {errors[0]}; see {index_path}",
                          "run_errors")
    return {"action": "stop", "mode": state["mode"], "folder": state["folder"], "index": str(index_path)}


# ---- live services -----------------------------------------------------------------------------


def is_executable_file(path):
    return path.is_file() and os.access(path, os.X_OK)


def resolve_owo_bin():
    """Locate the signed `owo` CLI binary: $OWO_BIN, PATH, ~/.local/bin/owo, or ~/.owo/global/releases/current/owo."""
    override = os.environ.get("OWO_BIN", "").strip()
    if override:
        override_path = Path(override).expanduser()
        if is_executable_file(override_path):
            return os.path.abspath(override_path)
        raise RunnerError(f"OWO_BIN points to a missing or non-executable binary: {override}", "owo_missing")
    on_path = shutil.which("owo")
    if on_path:
        return on_path
    owo_home_env = os.environ.get("OWO_HOME", "").strip()
    owo_home = Path(owo_home_env).expanduser() if owo_home_env else Path.home() / ".owo"
    for candidate in (Path.home() / ".local" / "bin" / "owo", owo_home / "global" / "releases" / "current" / "owo"):
        if is_executable_file(candidate):
            return os.path.abspath(candidate)
    raise RunnerError(
        "owo CLI not found (checked OWO_BIN, PATH, ~/.local/bin/owo, ~/.owo/global/releases/current/owo)",
        "owo_missing",
    )


def owo_call(arguments, timeout_seconds=10):
    """Run one signed `owo` CLI command against owod and parse its JSON object stdout."""
    owo_bin = resolve_owo_bin()
    label = " ".join(arguments[:2])
    try:
        result = subprocess.run(
            [owo_bin, *arguments],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        raise RunnerError(f"owo {label} timed out after {timeout_seconds} s", "owod_timeout") from error
    except OSError as error:
        raise RunnerError(f"cannot run owo ({owo_bin}) for {label}: {error}", "owod_error") from error
    if result.returncode != 0:
        detail = "\n".join(part for part in (result.stderr.strip(), result.stdout.strip()) if part)
        detail = detail or f"exit {result.returncode}"
        kind = "owod_timeout" if OWO_TIMEOUT_PATTERN.search(detail) else "owod_error"
        raise RunnerError(f"owo {label} failed (exit {result.returncode}): {detail}", kind)
    try:
        payload = json.loads(result.stdout)
    except ValueError as error:
        raise RunnerError(
            f"owo {label} returned non-JSON stdout: {result.stdout.strip()[:200]}", "owod_error"
        ) from error
    if not isinstance(payload, dict):
        raise RunnerError(f"owo {label} returned unexpected JSON: {str(payload)[:200]}", "owod_error")
    return payload


def bundle_version(app_path):
    try:
        with open(app_path / "Contents" / "Info.plist", "rb") as plist_file:
            data = plistlib.load(plist_file)
    except (OSError, plistlib.InvalidFileException, xml.parsers.expat.ExpatError) as error:
        return f"unknown ({error})"
    if not isinstance(data, dict):
        return "unknown"
    version = data.get("CFBundleShortVersionString")
    return version if isinstance(version, str) and version.strip() else "unknown"


def git_short_commit(directory):
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "--short", "HEAD"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else None


def bundle_commit(app_path, fallback_dir=None):
    try:
        with open(app_path / "Contents" / "Info.plist", "rb") as plist_file:
            data = plistlib.load(plist_file)
    except (OSError, plistlib.InvalidFileException, xml.parsers.expat.ExpatError):
        data = None
    raw = data.get("OwoBuildCommit") if isinstance(data, dict) else None
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if fallback_dir is not None:
        return git_short_commit(fallback_dir) or "unknown"
    return "unknown"


def format_speak_version(short_version, commit):
    if not commit or commit == "unknown":
        return short_version
    if "(" in short_version and ")" in short_version:
        return short_version
    return f"{short_version} ({commit})"


class LiveServices:
    """The real owod, ffmpeg and Wispr behind the calls the runner makes."""

    def __init__(self):
        self.recorder_processes = {}

    def _auto_paste_is_explicitly_off(self):
        response = owo_call(["config", "get", "speak.auto_paste"])
        if not isinstance(response.get("found"), bool):
            raise RunnerError(
                f"owo config get speak.auto_paste returned unexpected response: {str(response)[:200]}",
                "owod_error",
            )
        return response["found"] and response.get("value") is False

    def turn_auto_paste_off(self):
        """Save prior speak.auto_paste (default True if unset) and set it to false; returns None if already off."""
        if self._auto_paste_is_explicitly_off():
            return None
        updated = owo_call(["config", "set", "speak.auto_paste=false"])
        return {"previous_auto_paste": True, "changed_rev": updated.get("config_rev")}

    def restore_auto_paste(self, saved):
        if not isinstance(saved, dict) or not saved.get("previous_auto_paste"):
            return
        if not self._auto_paste_is_explicitly_off():
            return  # user already changed speak.auto_paste mid-run
        owo_call(["config", "set", "speak.auto_paste=true"])

    def speak_action(self, action, arguments=None, timeout_seconds=10):
        command = ["speak", action]
        if arguments:
            command.extend(["--json", json.dumps(arguments)])
        return owo_call(command, timeout_seconds=timeout_seconds + 5)

    def start_speak(self, mode):
        return self.speak_action(f"{mode}_start", {"title": "compare-wispr"} if mode == "meeting" else {})

    def cancel_speak(self, mode):
        return self.speak_action("dictation_cancel" if mode == "dictation" else "meeting_stop",
                                 timeout_seconds=OWOD_MAX_CALL_SECONDS)

    def stop_speak(self, mode, started_at):
        try:
            return self.speak_action(f"{mode}_stop", timeout_seconds=OWOD_MAX_CALL_SECONDS)
        except RunnerError as error:
            if error.kind != "owod_timeout":
                raise
        # owod gave up after 30 s but Speak keeps transcribing: wait for it, then find the record it wrote
        give_up_at = time.monotonic() + SPEAK_TRANSCRIBE_WAIT_SECONDS
        while self.speak_action("status").get("state") in SPEAK_BUSY_STATES:
            if time.monotonic() > give_up_at:
                raise RunnerError(f"OwO Speak still busy {SPEAK_TRANSCRIBE_WAIT_SECONDS} s after stop",
                                  "speak_still_busy")
            time.sleep(1)
        return self.newest_record_since(mode, started_at)

    def newest_record_since(self, mode, started_at):
        records, offset = [], 0
        while offset is not None:
            page = self.speak_action(f"{mode}_list", {"offset": offset})
            records += page.get("records", [])
            offset = page.get("next_offset")
        started_ms = started_at.timestamp() * 1000
        matches = [record for record in records if record.get("created_at_ms", 0) >= started_ms]
        if not matches:
            raise RunnerError(f"OwO Speak stop timed out and no {mode} record was written after the run started",
                              "speak_error")
        return matches[-1]  # Speak lists records oldest first

    def read_speak(self, mode, record_id):
        return self.speak_action(f"{mode}_read", {"id": record_id})

    def start_recorder(self, audio_path):
        ffmpeg_path = shutil.which("ffmpeg")  # OwO Macros runs scripts with zsh -lc, so Homebrew's PATH is loaded
        if not ffmpeg_path:
            raise RunnerError("ffmpeg not found on PATH; brew install ffmpeg", "ffmpeg_missing")
        log_path = audio_path.with_name("ffmpeg.log")
        with open(log_path, "w") as log_file:
            process = subprocess.Popen(
                [ffmpeg_path, "-hide_banner", "-nostdin", "-loglevel", "warning", "-f", "avfoundation",
                 "-i", ":default", "-ac", "1", "-ar", "16000", str(audio_path)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log_file, start_new_session=True)
        time.sleep(FFMPEG_START_CHECK_SECONDS)
        if process.poll() is not None:
            raise RunnerError(f"ffmpeg exited with {process.returncode} right after start (no mic access?): "
                              f"{log_path.read_text().strip()[-400:]}", "ffmpeg_failed")
        self.recorder_processes[process.pid] = process
        return process.pid

    def stop_recorder(self, process_id):
        process = self.recorder_processes.pop(process_id, None)
        if process is None and not is_ffmpeg(process_id):
            raise RunnerError(f"ffmpeg (pid {process_id}) was not running at stop; audio.wav may be cut short",
                              "ffmpeg_failed")
        os.kill(process_id, signal.SIGINT)  # SIGINT lets ffmpeg finish the WAV header
        deadline = time.monotonic() + FFMPEG_STOP_TIMEOUT_SECONDS
        while (process.poll() is None) if process else is_running(process_id):
            if time.monotonic() > deadline:
                try:
                    os.kill(process_id, signal.SIGKILL)
                except ProcessLookupError:
                    return  # it finished on its own just now
                raise RunnerError(f"ffmpeg (pid {process_id}) ignored SIGINT and was killed; audio.wav may be broken",
                                  "ffmpeg_failed")
            time.sleep(0.1)

    def toggle_wispr(self, action):
        return wispr.toggle_hands_free(action)

    def read_wispr(self, since, until):
        entries = wispr.wait_for_entries(wispr.WISPR_STORE_PATH, since, until, WISPR_WAIT_SECONDS)
        return {"store": str(wispr.WISPR_STORE_PATH), "since": since.isoformat(), "until": until.isoformat(),
                "entries": entries}

    def describe_environment(self):
        bundle = next((path for path in Path(__file__).resolve().parents if path.suffix == ".app"), None)
        speak_app = bundle or next((path for path in SPEAK_APP_PATHS if path.is_dir()), SPEAK_APP_PATHS[0])
        short_version = bundle_version(speak_app)
        fallback_dir = None if (bundle is not None or speak_app.is_dir()) else Path(__file__).resolve().parent
        speak_commit = bundle_commit(speak_app, fallback_dir=fallback_dir)
        return {
            "mic_device": default_input_device(),
            "speak_version": format_speak_version(short_version, speak_commit),
            "speak_commit": speak_commit,
            "wispr_version": bundle_version(WISPR_APP_PATH),
            "host": socket.gethostname(),
        }


def is_running(process_id):
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_ffmpeg(process_id):
    result = subprocess.run(["ps", "-p", str(process_id), "-o", "comm="], capture_output=True, text=True)
    return result.returncode == 0 and Path(result.stdout.strip()).name == "ffmpeg"


def default_input_device():
    """ffmpeg records avfoundation's :default; name it from system_profiler. A failure names the reason instead."""
    try:
        result = subprocess.run(["system_profiler", "SPAudioDataType", "-json"], capture_output=True, text=True,
                                timeout=15)
        items = json.loads(result.stdout)["SPAudioDataType"][0]["_items"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as error:
        return f"default (name unknown: {error})"
    names = [item.get("_name") for item in items if item.get("coreaudio_default_audio_input_device") == "spaudio_yes"]
    return names[0] if names else "default (name unknown)"


# ---- command line ------------------------------------------------------------------------------


def run(arguments, services, compare_directory, now):
    parser = wispr.JsonErrorArgumentParser(prog="compare-wispr", description="Speak vs Wispr compare runs.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("start", help="start a run").add_argument("mode", choices=MODES, nargs="?",
                                                                  default="dictation")
    commands.add_parser("stop", help="stop the live run and write its folder")
    commands.add_parser("status", help="exit 0 if a run is active, 3 if not")
    commands.add_parser("toggle", help="stop the live run, or start a dictation run")
    try:
        options = parser.parse_args(arguments)
        if options.command == "status":
            return run_state.status_main(compare_directory)
        if options.command == "stop" and read_state(compare_directory) is None:
            print(json.dumps({"action": "stop", "active": False, "message": "no active run; nothing touched"}))
            return EXIT_NO_ACTIVE_RUN
        compare_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_descriptor = os.open(compare_directory / LOCK_FILE_NAME, os.O_WRONLY | os.O_CREAT, 0o600)
        with os.fdopen(lock_descriptor, "w") as lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RunnerError("another compare-wispr command is still running", "busy") from error
            if options.command == "stop" or (options.command == "toggle" and read_state(compare_directory)):
                output = stop_run(services, compare_directory, now)
            else:
                output = start_run(getattr(options, "mode", "dictation"), services, compare_directory, now)
    except RECOVERABLE_ERRORS as error:
        print(json.dumps({"error": str(error), "kind": error_kind(error)}), file=sys.stderr)
        return 1
    print(json.dumps(output, indent=2))
    return 0


def main():
    try:
        return run(sys.argv[1:], LiveServices(), COMPARE_DIRECTORY, lambda: datetime.now(timezone.utc))
    except Exception as error:  # last resort: callers parse stderr as JSON, so never let a traceback out
        print(json.dumps({"error": f"{type(error).__name__}: {error}", "kind": "unexpected"}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
