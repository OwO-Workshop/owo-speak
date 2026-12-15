#!/usr/bin/env python3
"""Self-tests for tools/wispr-shadow/owo-shadow-record against fake read-only flow.sqlite fixtures."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent / "owo-shadow-record"


def make_fake_owo(bin_dir: Path, calls_log: Path) -> Path:
    stub = bin_dir / "owo"
    stub.write_text(
        f"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

calls_log = Path({str(calls_log)!r})
args = sys.argv[1:]
with calls_log.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")

if args[:2] == ["speak", "dictation_start"]:
    target = ""
    for a in args[2:]:
        if a.startswith("active_target="):
            target = a.split("=", 1)[1]
    state = Path(os.environ["FAKE_OWO_STATE"])
    state.write_text(target, encoding="utf-8")
    print(json.dumps({{"state": "listening", "active_target": target}}))
    raise SystemExit(0)

if args[:2] == ["speak", "dictation_stop"]:
    state = Path(os.environ["FAKE_OWO_STATE"])
    target = state.read_text(encoding="utf-8").strip() if state.exists() else ""
    slug = target[len("shadow:"):] if target.startswith("shadow:") else ""
    shadow_dir = os.environ.get("FAKE_SHADOW_DIR", "")
    if slug and shadow_dir:
        run_dir = Path(shadow_dir) / slug
        run_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(run_dir, 0o700)
        for name, body in [
            ("audio.wav", b"RIFF\\x24\\x00\\x00\\x00WAVEfmt "),
            ("speak_raw.txt", b"hello owo raw"),
            ("speak_meta.json", json.dumps({{
                "record_id": "dict-test-1",
                "created_at_ms": 1700000000000,
                "duration_ms": 1200,
                "sample_rate_hz": 16000,
                "sample_count": 19200,
                "language": "en",
                "snippet_expanded_text": "hello OwO expanded",
            }}, sort_keys=True).encode("utf-8")),
        ]:
            p = run_dir / name
            p.write_bytes(body)
            os.chmod(p, 0o600)
    print(json.dumps({{"id": "dict-test-1", "text": "hello OwO expanded", "active_target": target}}))
    raise SystemExit(0)

if args[:2] == ["macros", "upsert"]:
    print(json.dumps({{"binding": {{"id": "ok"}}, "total": 1}}))
    raise SystemExit(0)

if args[:2] == ["macros", "delete"]:
    print(json.dumps({{"deleted": True}}))
    raise SystemExit(0)

print("unexpected fake owo call:", args, file=sys.stderr)
raise SystemExit(2)
""",
        encoding="utf-8",
    )
    os.chmod(stub, 0o755)
    return stub


class ShadowRecordScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="owo-shadow-script-test-"))
        self.owo_home = self.tmp / "owo_home"
        self.shadow_dir = self.tmp / "shadow_out"
        self.bin_dir = self.tmp / "bin"
        self.bin_dir.mkdir(parents=True)
        self.calls_log = self.tmp / "owo_calls.jsonl"
        self.fake_state = self.tmp / "fake_owo_state.txt"
        self.fake_owo = make_fake_owo(self.bin_dir, self.calls_log)
        self.wispr_db = self.tmp / "flow.sqlite"

        self.env = os.environ.copy()
        self.env.update(
            {
                "OWO_HOME": str(self.owo_home),
                "OWO_BIN": str(self.fake_owo),
                "OWO_SHADOW_WISPR_DB": str(self.wispr_db),
                "OWO_SHADOW_NO_HOTKEY": "1",
                "OWO_SHADOW_NO_OSASCRIPT": "1",
                "WISPR_POLL_TIMEOUT_SEC": "1.5",
                "WISPR_POLL_INTERVAL_SEC": "0.05",
                "FAKE_OWO_STATE": str(self.fake_state),
                "FAKE_SHADOW_DIR": str(self.shadow_dir),
            }
        )
        self.env.pop("OWO_SPEAK_SHADOW_DIR", None)

    def tearDown(self) -> None:
        for p in (self.wispr_db, self.tmp):
            if p.exists():
                try:
                    os.chmod(p, 0o700 if p.is_dir() else 0o600)
                except OSError:
                    pass
        subprocess.run(["rm", "-rf", str(self.tmp)], check=False)

    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_end_to_end_toggle_with_readonly_wispr_sqlite_fixture(self) -> None:
        # 1. Create Wispr Flow SQLite fixture with a baseline row.
        conn = sqlite3.connect(self.wispr_db)
        conn.execute(
            "CREATE TABLE History ("
            "transcriptEntityId TEXT, asrText TEXT, formattedText TEXT, timestamp REAL)"
        )
        conn.execute(
            "INSERT INTO History VALUES ('old-1', 'old raw', 'Old formatted.', 1700000000.0)"
        )
        conn.commit()
        conn.close()

        # 2. Enable shadow dir and verify 0600 pointer file + idle status.
        res_en = self.run_cli("enable", str(self.shadow_dir))
        self.assertEqual(res_en.returncode, 0, res_en.stderr)
        ptr = self.owo_home / "products" / "speak" / ".shadow-dir"
        self.assertEqual(stat.S_IMODE(os.lstat(ptr).st_mode), 0o600)
        self.assertEqual(ptr.read_text(encoding="utf-8").strip(), os.path.realpath(self.shadow_dir))

        res_idle = self.run_cli("status", "--is-active")
        self.assertEqual(res_idle.returncode, 3)

        # 3. Toggle start.
        res_start = self.run_cli("toggle")
        self.assertEqual(res_start.returncode, 0, res_start.stderr)
        started = json.loads(res_start.stdout)
        run_id = started["run_id"]
        self.assertRegex(run_id, r"^\d{8}T\d{6}Z-[a-zA-Z0-9_-]+-[0-9a-f]{8}$")
        self.assertEqual(self.run_cli("status", "--is-active").returncode, 0)

        # 4. Simulate Wispr Flow writing a new dictation row, then chmod 0444 to prove strict read-only query.
        conn = sqlite3.connect(self.wispr_db)
        conn.execute(
            "INSERT INTO History VALUES ('new-2', 'wispr raw transcript', 'Wispr formatted transcript.', 1799999999.5)"
        )
        conn.commit()
        conn.close()
        os.chmod(self.wispr_db, 0o444)

        # 5. Toggle stop -> removes state file, stops Speak, reads Wispr read-only, writes paired files.
        res_stop = self.run_cli("toggle")
        self.assertEqual(res_stop.returncode, 0, res_stop.stderr)
        stopped = json.loads(res_stop.stdout)
        self.assertTrue(stopped["wispr_matched"])
        self.assertTrue(stopped["has_audio_wav"])
        self.assertTrue(stopped["has_speak_raw"])
        self.assertEqual(self.run_cli("status", "--is-active").returncode, 3)

        run_dir = self.shadow_dir / run_id
        self.assertEqual(stat.S_IMODE(os.lstat(run_dir).st_mode), 0o700)
        for fname in ("audio.wav", "speak_raw.txt", "speak_meta.json", "wispr_raw.txt", "wispr_formatted.txt", "meta.json"):
            fpath = run_dir / fname
            self.assertTrue(fpath.is_file(), f"missing {fname}")
            self.assertEqual(stat.S_IMODE(os.lstat(fpath).st_mode), 0o600, f"expected 0600 on {fname}")

        self.assertEqual((run_dir / "speak_raw.txt").read_text(encoding="utf-8"), "hello owo raw")
        self.assertEqual((run_dir / "wispr_raw.txt").read_text(encoding="utf-8"), "wispr raw transcript")
        self.assertEqual((run_dir / "wispr_formatted.txt").read_text(encoding="utf-8"), "Wispr formatted transcript.")

        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["run_id"], run_id)
        self.assertTrue(meta["host"])
        self.assertGreaterEqual(meta["stopped_at_ms"], meta["started_at_ms"])
        self.assertEqual(meta["speak"]["record_id"], "dict-test-1")
        self.assertEqual(meta["speak"]["snippet_expanded_text"], "hello OwO expanded")
        self.assertTrue(meta["wispr_source"]["matched"])
        self.assertEqual(meta["wispr_source"]["table"], "History")
        self.assertEqual(meta["wispr_source"]["columns_used"]["raw"], "asrText")
        self.assertEqual(meta["wispr_source"]["columns_used"]["formatted"], "formattedText")

        # 6. Disable removes pointer file cleanly.
        self.assertEqual(self.run_cli("disable").returncode, 0)
        self.assertFalse(ptr.exists())

    def test_dynamic_schema_column_fallback_and_macro_install_uninstall(self) -> None:
        # Alternate schema (lowercase table + snake_case columns) proves dynamic PRAGMA inspection.
        conn = sqlite3.connect(self.wispr_db)
        conn.execute("CREATE TABLE history (id TEXT, raw_text TEXT, edited_text TEXT, created_at_ms INTEGER)")
        conn.commit()
        conn.close()

        self.assertEqual(self.run_cli("enable", str(self.shadow_dir)).returncode, 0)
        res_start = self.run_cli("start")
        self.assertEqual(res_start.returncode, 0, res_start.stderr)
        run_id = json.loads(res_start.stdout)["run_id"]

        conn = sqlite3.connect(self.wispr_db)
        conn.execute("INSERT INTO history VALUES ('id-9', 'alt raw', 'Alt Edited.', 1800000000123)")
        conn.commit()
        conn.close()

        res_stop = self.run_cli("stop")
        self.assertEqual(res_stop.returncode, 0, res_stop.stderr)
        run_dir = self.shadow_dir / run_id
        self.assertEqual((run_dir / "wispr_raw.txt").read_text(encoding="utf-8"), "alt raw")
        self.assertEqual((run_dir / "wispr_formatted.txt").read_text(encoding="utf-8"), "Alt Edited.")

        # install-macro with cmd+o:double_tap warns cleanly and detaches with &!
        res_warn = self.run_cli("install-macro", "--hotkey", "cmd+o:double_tap")
        self.assertEqual(res_warn.returncode, 0, res_warn.stderr)
        self.assertIn("LiveHotkeyMonitor", res_warn.stderr)

        # install-macro with default cmd+shift+o:single_tap has no warning
        res_default = self.run_cli("install-macro")
        self.assertEqual(res_default.returncode, 0, res_default.stderr)
        self.assertEqual(res_default.stderr.strip(), "")

        calls = [json.loads(line) for line in self.calls_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        upsert_calls = [c for c in calls if c[:2] == ["macros", "upsert"]]
        self.assertEqual(len(upsert_calls), 2)
        payload = json.loads(upsert_calls[-1][3])
        self.assertEqual(payload["trigger"]["modifiers"], ["cmd", "shift"])
        self.assertEqual(payload["trigger"]["key"], "o")
        self.assertEqual(payload["trigger"]["gesture"], "single_tap")
        self.assertIn("&!", payload["action"]["script"])

        res_un = self.run_cli("uninstall-macro")
        self.assertEqual(res_un.returncode, 0, res_un.stderr)


if __name__ == "__main__":
    unittest.main()
