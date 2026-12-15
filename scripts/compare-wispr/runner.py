"""compare-wispr runner: record one speech with OwO Speak and Wispr Flow at once, into one folder.

  compare-wispr start dictation|meeting   start ffmpeg (default mic), Speak and Wispr hands-free; Speak auto-paste off
  compare-wispr stop                      stop all three, restore auto-paste, write the run folder
  compare-wispr toggle                    stop if a run is live, else start dictation (OwO Macros' ⌘O ×2)

Each run gets ~/.owo/products/speak/compare/<UTC timestamp>-<mode>/ (0700) holding audio.wav, ffmpeg.log,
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
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

import wispr

COMPARE_DIRECTORY = Path.home() / ".owo" / "products" / "speak" / "compare"
STATE_FILE_NAME = "run.json"
LOCK_FILE_NAME = "run.lock"
MODES = ("dictation", "meeting")
WISPR_WINDOW_LEAD_SECONDS = 2  # Wispr stamps History.timestamp at its own start, a little before our toggle returns
WISPR_WAIT_SECONDS = 20
OWOD_SOCKET_PATH = Path(os.environ.get("OWO_HOME", Path.home() / ".owo")) / "global" / "run" / "owod.sock"
SPEAK_STOP_TIMEOUT_SECONDS = 180  # stop returns after Speak finishes transcribing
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
        f"| Wispr Flow version | {table_cell(environment.get('wispr_version'))} |",
        f"| Host | {table_cell(environment.get('host'))} |",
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


def read_state(compare_directory):
    state_path = compare_directory / STATE_FILE_NAME
    try:
        return json.loads(state_path.read_text())
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise RunnerError(f"{state_path} is not valid JSON ({error}); delete it once nothing is recording",
                          "state_corrupt") from error


def start_run(mode, services, compare_directory, now):
    if read_state(compare_directory) is not None:
        raise RunnerError("a compare run is already live; run `compare-wispr stop` first", "already_running")
    started_at = now()
    folder = compare_directory / f"{started_at:%Y%m%dT%H%M%SZ}-{mode}"
    try:
        folder.mkdir(mode=0o700)
    except FileExistsError as error:
        raise RunnerError(f"run folder {folder} already exists; wait a second and retry", "folder_exists") from error
    os.chmod(folder, 0o700)
    state = {"folder": str(folder), "mode": mode, "started_at": started_at.isoformat(), "environment": {},
             "auto_paste_before": None, "recorder_pid": None, "speak_started": False, "wispr_started": False}
    state_path = compare_directory / STATE_FILE_NAME
    write_json(state_path, state)

    steps = [
        ("read run environment", lambda: state.update(environment=services.describe_environment())),
        ("turn Speak auto-paste off", lambda: turn_auto_paste_off(services, state, state_path)),
        ("start ffmpeg", lambda: state.update(recorder_pid=services.start_recorder(folder / "audio.wav"))),
        ("start OwO Speak", lambda: (services.start_speak(mode), state.update(speak_started=True))),
        ("start Wispr", lambda: (services.toggle_wispr("start"), state.update(wispr_started=True))),
    ]
    for label, step in steps:
        try:
            step()
        except RECOVERABLE_ERRORS as error:
            message = f"{label}: {error_kind(error)}: {error}"
            index_path = finish_run(state, services, compare_directory, now, [message], completed=False)
            raise RunnerError(f"start failed ({message}); stopped what had started, see {index_path}",
                              error_kind(error)) from error
        write_json(state_path, state)
    return {"action": "start", "mode": mode, "folder": str(folder)}


def turn_auto_paste_off(services, state, state_path):
    state["auto_paste_before"] = services.get_auto_paste()
    write_json(state_path, state)  # saved before the change, so a crash right after still knows what to restore
    services.set_auto_paste(False)


def finish_run(state, services, compare_directory, now, errors, completed):
    """Stop everything the state says started, write the run folder, drop the state. Returns index.md's path.

    completed=False (a failed start) cancels Speak and skips reading results.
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
        speak_raw = attempt("stop OwO Speak", lambda: services.stop_speak(mode))
        if isinstance(speak_raw, dict) and speak_raw.get("id"):
            full_record = attempt("read OwO Speak record", lambda: services.read_speak(mode, speak_raw["id"]))
            speak_raw = full_record if isinstance(full_record, dict) else speak_raw
    if state["auto_paste_before"] is not None:
        attempt("restore Speak auto-paste", lambda: services.set_auto_paste(state["auto_paste_before"]))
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
    os.chmod(index_path, 0o600)
    (compare_directory / STATE_FILE_NAME).unlink(missing_ok=True)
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


def owod_call(method, params, timeout_seconds=10):
    """One owo-ctl v2 request over owod.sock (u32 big-endian length + JSON; client request ids are odd)."""
    try:
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(timeout_seconds)
            connection.connect(str(OWOD_SOCKET_PATH))
            with connection.makefile("rb") as stream:
                def request(request_id, request_method, request_params):
                    payload = json.dumps({"id": request_id, "type": "req", "method": request_method,
                                          "params": request_params}).encode()
                    connection.sendall(len(payload).to_bytes(4, "big") + payload)
                    header = stream.read(4)
                    if len(header) != 4:
                        raise RunnerError(f"owod closed the connection during {request_method}", "owod_error")
                    reply = json.loads(stream.read(int.from_bytes(header, "big")))
                    if not reply.get("ok"):
                        raise RunnerError(f"owod {request_method} failed: {reply.get('error')}", "owod_error")
                    return reply.get("result", {})

                request(1, "hello", {"protocol": "owo-ctl", "protocol_version": "2.0.0",
                                     "min_protocol_version": "2.0.0", "role": "client",
                                     "client": {"version": "1.0.0", "pid": os.getpid(),
                                                "instance_id": f"compare-wispr-{os.getpid()}"}})
                return request(3, method, params)
    except (OSError, ValueError) as error:
        raise RunnerError(f"cannot reach owod at {OWOD_SOCKET_PATH} for {method}: {error}", "owod_error") from error


def bundle_version(app_path):
    try:
        with open(app_path / "Contents" / "Info.plist", "rb") as plist_file:
            return plistlib.load(plist_file).get("CFBundleShortVersionString", "unknown")
    except (OSError, plistlib.InvalidFileException) as error:
        return f"unknown ({error})"


class LiveServices:
    """The real owod, ffmpeg and Wispr behind the calls the runner makes."""

    def __init__(self):
        self.recorder_processes = {}

    def get_auto_paste(self):
        result = owod_call("config.get", {"key": "speak.auto_paste"})
        if not result.get("found"):
            return True  # owo-component.json default
        if not isinstance(result.get("value"), bool):
            raise RunnerError(f"speak.auto_paste is not a boolean: {result.get('value')!r}", "owod_error")
        return result["value"]

    def set_auto_paste(self, value):
        owod_call("config.set", {"entries": [{"key": "speak.auto_paste", "value": value}]})

    def speak_action(self, action, arguments=None, timeout_seconds=10):
        return owod_call("service.call", {"service_id": "speak", "action": action, "arguments": arguments or {},
                                          "timeout_ms": timeout_seconds * 1000}, timeout_seconds + 5)

    def start_speak(self, mode):
        return self.speak_action(f"{mode}_start", {"title": "compare-wispr"} if mode == "meeting" else {})

    def cancel_speak(self, mode):
        return self.speak_action("dictation_cancel" if mode == "dictation" else "meeting_stop",
                                 timeout_seconds=SPEAK_STOP_TIMEOUT_SECONDS)

    def stop_speak(self, mode):
        return self.speak_action(f"{mode}_stop", timeout_seconds=SPEAK_STOP_TIMEOUT_SECONDS)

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
                os.kill(process_id, signal.SIGKILL)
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
        return {"mic_device": default_input_device(), "speak_version": bundle_version(speak_app),
                "wispr_version": bundle_version(WISPR_APP_PATH), "host": socket.gethostname()}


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
    commands.add_parser("start", help="start a run").add_argument("mode", choices=MODES)
    commands.add_parser("stop", help="stop the live run and write its folder")
    commands.add_parser("toggle", help="stop the live run, or start a dictation run")
    try:
        options = parser.parse_args(arguments)
        compare_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(compare_directory / LOCK_FILE_NAME, "w") as lock_file:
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
