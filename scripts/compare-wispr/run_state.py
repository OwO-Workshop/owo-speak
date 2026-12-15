"""Where compare-wispr keeps its live-run state. The `compare-wispr` sh entry point answers `status` from the same
path without starting Python; this module serves `runner.py status` and the runner itself.
"""

import json
import os
import sys
from pathlib import Path

# Run folders, run.json and run.lock. Must match the compare-wispr sh entry point.
COMPARE_DIRECTORY = Path(os.environ.get("OWO_COMPARE_DIR") or Path.home() / "Documents" / "owo-compare")
STATE_FILE_NAME = "run.json"
EXIT_NO_ACTIVE_RUN = 3


class StateCorruptError(ValueError):
    kind = "state_corrupt"


def read_state(compare_directory):
    """The live run's state, or None when no run is active."""
    state_path = Path(compare_directory) / STATE_FILE_NAME
    try:
        return json.loads(state_path.read_text())
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise StateCorruptError(f"{state_path} is not valid JSON ({error}); "
                                "delete it once nothing is recording") from error


def status(compare_directory):
    """(exit code, JSON-ready dict): 0 with the run's folder, mode and start when a run is active, else 3."""
    state = read_state(compare_directory)
    if state is None:
        return EXIT_NO_ACTIVE_RUN, {"active": False}
    return 0, {"active": True, "folder": state.get("folder"), "mode": state.get("mode"),
               "started_at": state.get("started_at")}


def status_main(compare_directory=COMPARE_DIRECTORY):
    """`compare-wispr status`: prints JSON, exits 0 (run active), 3 (no run) or 1 (unreadable state)."""
    try:
        exit_code, output = status(compare_directory)
    except StateCorruptError as error:
        print(json.dumps({"error": str(error), "kind": error.kind}), file=sys.stderr)
        return 1
    print(json.dumps(output))
    return exit_code
