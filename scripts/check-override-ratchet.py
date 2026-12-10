#!/usr/bin/env python3
"""ADR-0004 native-first vetting gate and structural ratchet linter for OwO Speak.

Enforces the structural ceilings pinned in `scripts/override-ceiling.json`:
1. Duplicate inline UI renderer LOC (`duplicate_ui_paths`, `max_duplicate_ui_loc`).
2. God-file max single-file LOC (`live_app`, `abilities`, `commands`, `control_socket`).
3. Workspace `unsafe` token count, `unsafe` file count, and `macos_sys.rs` `unsafe` count.

Strips Rust comments, string literals, and char literals before scanning so
doc comments and error strings never false-positive.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

UNSAFE_KW_RE = re.compile(r"\bunsafe\b")


def is_ident_char(ch: str) -> bool:
    """Returns True for ASCII/Unicode identifier characters or underscore."""
    return ch.isalnum() or ch == "_"


def strip_rust_comments_and_strings(source: str) -> str:
    """Replaces Rust comments, string literals, and char literals with spaces while preserving line numbers."""
    n = len(source)
    i = 0
    out: list[str] = []

    if source.startswith("#!") and not source.startswith("#!["):
        newline = source.find("\n")
        if newline == -1:
            return ""
        out.append(" " * newline)
        out.append("\n")
        i = newline + 1

    while i < n:
        ch = source[i]

        # Raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#.
        if ch in ("r", "b", "c") and (i == 0 or not is_ident_char(source[i - 1])):
            j = i
            if ch in ("b", "c") and j + 1 < n and source[j + 1] == "r":
                j += 1
            if source[j] == "r":
                k = j + 1
                while k < n and source[k] == "#":
                    k += 1
                if k < n and source[k] == '"':
                    end_seq = '"' + "#" * (k - (j + 1))
                    i = k + 1
                    out.append(" ")
                    while i < n:
                        if source.startswith(end_seq, i):
                            i += len(end_seq)
                            break
                        if source[i] == "\n":
                            out.append("\n")
                        i += 1
                    continue

        # Byte or C string literals: b"...", c"...".
        if (
            ch in ("b", "c")
            and i + 1 < n
            and source[i + 1] == '"'
            and (i == 0 or not is_ident_char(source[i - 1]))
        ):
            i += 2
            out.append(" ")
            while i < n:
                if source[i] == "\\":
                    if i + 1 < n and source[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if source[i] == "\n":
                    out.append("\n")
                if source[i] == '"':
                    i += 1
                    break
                i += 1
            continue

        # Normal string literals: "...".
        if ch == '"':
            i += 1
            out.append(" ")
            while i < n:
                if source[i] == "\\":
                    if i + 1 < n and source[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if source[i] == "\n":
                    out.append("\n")
                if source[i] == '"':
                    i += 1
                    break
                i += 1
            continue

        # Char and byte-char literals ('x', '\n', '"', b'x') vs lifetimes ('a).
        if ch == "'" or (
            ch == "b"
            and i + 1 < n
            and source[i + 1] == "'"
            and (i == 0 or not is_ident_char(source[i - 1]))
        ):
            quote_idx = i + 1 if ch == "b" else i
            if quote_idx + 2 < n and source[quote_idx + 1] == "\\":
                k = quote_idx + 3
                while k < n and source[k] not in ("'", "\n"):
                    k += 1
                if k < n and source[k] == "'":
                    out.append(" ")
                    i = k + 1
                    continue
            elif (
                quote_idx + 2 < n
                and source[quote_idx + 2] == "'"
                and source[quote_idx + 1] != "\n"
            ):
                out.append(" ")
                i = quote_idx + 3
                continue
            out.append(ch)
            i += 1
            continue

        # Line comments: //, ///, //!, ////.
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                i += 1
            continue

        # Nested block comments: /* ... */, /** ... */, /*! ... */.
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            i += 2
            out.append(" ")
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def count_unsafe_keywords(stripped: str) -> list[int]:
    """Returns 1-based line numbers of `unsafe` tokens in stripped Rust source."""
    lines: list[int] = []
    for line_no, line in enumerate(stripped.splitlines(), start=1):
        for _ in UNSAFE_KW_RE.finditer(line):
            lines.append(line_no)
    return lines


def validate_non_neg_int(config: dict, key: str, config_path: pathlib.Path) -> int | None:
    """Validates that `config[key]` is a non-negative integer (excluding bool)."""
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        print(
            f"error: invalid `{key}` in {config_path} (expected non-negative int)",
            file=sys.stderr,
        )
        return None
    return value


def validate_string_list(config: dict, key: str, config_path: pathlib.Path) -> list[str] | None:
    """Validates that `config[key]` is a list of non-empty strings."""
    value = config.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        print(
            f"error: invalid `{key}` in {config_path} (expected list of non-empty strings)",
            file=sys.stderr,
        )
        return None
    return value


def max_loc_for_module(repo_root: pathlib.Path, stem: str) -> tuple[int, str]:
    """Returns `(max_loc, worst_rel_path)` across `<stem>.rs` and `<stem>/**/*.rs`."""
    candidates: list[pathlib.Path] = []
    single = repo_root / f"{stem}.rs"
    if single.is_file():
        candidates.append(single)
    subdir = repo_root / stem
    if subdir.is_dir():
        candidates.extend(sorted(subdir.rglob("*.rs")))

    worst_loc = 0
    worst_rel = f"{stem}.rs"
    for path in candidates:
        loc = len(path.read_text(encoding="utf-8").splitlines())
        if loc > worst_loc:
            worst_loc = loc
            worst_rel = path.relative_to(repo_root).as_posix()
    return worst_loc, worst_rel


def run_self_test() -> int:
    """Verifies the Rust comment/string stripper and unsafe counter on edge cases."""
    sample = (
        '// unsafe in line comment\n'
        '/* unsafe /* nested unsafe */ still comment */\n'
        'let s = "unsafe in string";\n'
        'let r = r#"unsafe in raw string"#;\n'
        'let c = \'u\';\n'
        'unsafe fn real_one() { unsafe { let _ = 1; } }\n'
    )
    stripped = strip_rust_comments_and_strings(sample)
    lines = count_unsafe_keywords(stripped)
    if lines != [6, 6]:
        print(f"error: self-test failed: expected [6, 6], got {lines}", file=sys.stderr)
        return 1
    print("override-ratchet self-test ok")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parses CLI flags for `--repo-root`, `--config`, `--self-test`, and `--print-current`."""
    default_root = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="ADR-0004 override governance ratchet gate.")
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=default_root,
        help="Repository root containing `crates/` and `scripts/`.",
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=None,
        help="Path to override-ceiling.json (defaults to <repo-root>/scripts/override-ceiling.json).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in parser self-test and exit.",
    )
    parser.add_argument(
        "--print-current",
        action="store_true",
        help="Print current measured metrics as JSON and exit 0.",
    )
    return parser.parse_args(argv)


def measure_metrics(repo_root: pathlib.Path, duplicate_ui_paths: list[str], macos_sys_path: str) -> dict:
    """Measures all ADR-0004 structural metrics across the repository."""
    crates_dir = repo_root / "crates"
    rust_files = sorted(crates_dir.rglob("*.rs"))

    dup_ui_loc = 0
    for rel in duplicate_ui_paths:
        p = repo_root / rel
        if p.is_file():
            dup_ui_loc += len(p.read_text(encoding="utf-8").splitlines())

    live_app_loc, live_app_worst = max_loc_for_module(repo_root, "crates/owo-app/src/live_app")
    abilities_loc, abilities_worst = max_loc_for_module(repo_root, "crates/owo-app/src/abilities")
    commands_loc, commands_worst = max_loc_for_module(repo_root, "crates/owo-app/src/commands")
    control_socket_loc, control_socket_worst = max_loc_for_module(
        repo_root, "crates/owo-store/src/control_socket"
    )

    total_unsafe = 0
    unsafe_files = 0
    macos_sys_unsafe = 0
    for full_path in rust_files:
        rel_path = full_path.relative_to(repo_root).as_posix()
        source = full_path.read_text(encoding="utf-8")
        stripped = strip_rust_comments_and_strings(source)
        hits = count_unsafe_keywords(stripped)
        if hits:
            total_unsafe += len(hits)
            unsafe_files += 1
        if rel_path == macos_sys_path:
            macos_sys_unsafe = len(hits)

    return {
        "duplicate_ui_loc": dup_ui_loc,
        "live_app_file_loc": live_app_loc,
        "live_app_worst": live_app_worst,
        "abilities_file_loc": abilities_loc,
        "abilities_worst": abilities_worst,
        "commands_file_loc": commands_loc,
        "commands_worst": commands_worst,
        "control_socket_file_loc": control_socket_loc,
        "control_socket_worst": control_socket_worst,
        "workspace_unsafe": total_unsafe,
        "workspace_unsafe_files": unsafe_files,
        "macos_sys_unsafe": macos_sys_unsafe,
        "scanned_rs_files": len(rust_files),
    }


def main(argv: list[str] | None = None) -> int:
    """Runs all ADR-0004 override governance ratchet checks."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return run_self_test()

    repo_root = args.repo_root.resolve()
    crates_dir = repo_root / "crates"
    if not crates_dir.is_dir():
        print(f"error: crates directory missing: {crates_dir}", file=sys.stderr)
        return 2

    if args.print_current:
        metrics = measure_metrics(
            repo_root,
            ["crates/owo-app/src/ui_webview.rs"],
            "crates/owo-macos/src/macos_sys.rs",
        )
        print(json.dumps(metrics, indent=2))
        return 0

    config_path = (
        args.config.resolve()
        if args.config is not None
        else (repo_root / "scripts" / "override-ceiling.json")
    )

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        print(f"error: failed to read {config_path}: {err}", file=sys.stderr)
        return 2

    if not isinstance(config, dict):
        print(f"error: {config_path} must contain a JSON object", file=sys.stderr)
        return 2

    duplicate_ui_paths = validate_string_list(config, "duplicate_ui_paths", config_path)
    macos_sys_path = config.get("macos_sys_path", "crates/owo-macos/src/macos_sys.rs")
    if not isinstance(macos_sys_path, str) or not macos_sys_path:
        print(f"error: invalid `macos_sys_path` in {config_path}", file=sys.stderr)
        return 2

    int_keys = [
        "max_duplicate_ui_loc",
        "max_live_app_file_loc",
        "max_abilities_file_loc",
        "max_commands_file_loc",
        "max_control_socket_file_loc",
        "max_workspace_unsafe",
        "max_workspace_unsafe_files",
        "max_macos_sys_unsafe",
    ]
    ceilings: dict[str, int] = {}
    for key in int_keys:
        val = validate_non_neg_int(config, key, config_path)
        if val is None:
            return 2
        ceilings[key] = val

    if duplicate_ui_paths is None:
        return 2

    m = measure_metrics(repo_root, duplicate_ui_paths, macos_sys_path)

    checks = [
        ("max_duplicate_ui_loc", m["duplicate_ui_loc"], "duplicate UI LOC"),
        (
            "max_live_app_file_loc",
            m["live_app_file_loc"],
            f"live_app max file LOC ({m['live_app_worst']})",
        ),
        (
            "max_abilities_file_loc",
            m["abilities_file_loc"],
            f"abilities max file LOC ({m['abilities_worst']})",
        ),
        (
            "max_commands_file_loc",
            m["commands_file_loc"],
            f"commands max file LOC ({m['commands_worst']})",
        ),
        (
            "max_control_socket_file_loc",
            m["control_socket_file_loc"],
            f"control_socket max file LOC ({m['control_socket_worst']})",
        ),
        ("max_workspace_unsafe", m["workspace_unsafe"], "workspace unsafe tokens"),
        ("max_workspace_unsafe_files", m["workspace_unsafe_files"], "workspace unsafe files"),
        ("max_macos_sys_unsafe", m["macos_sys_unsafe"], f"{macos_sys_path} unsafe tokens"),
    ]

    errors: list[str] = []
    hints: list[str] = []
    for key, actual, label in checks:
        ceiling = ceilings[key]
        if actual > ceiling:
            errors.append(f"{label} breach: {actual} exceeds {key} ({ceiling})")
        elif actual < ceiling:
            hints.append(f"ratchet-down hint: lower {key} from {ceiling} to {actual}")

    if errors:
        print("override-ratchet failed (ADR-0004):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        "override-ratchet ok: "
        f"dup_ui={m['duplicate_ui_loc']}/{ceilings['max_duplicate_ui_loc']}, "
        f"live_app={m['live_app_file_loc']}/{ceilings['max_live_app_file_loc']}, "
        f"abilities={m['abilities_file_loc']}/{ceilings['max_abilities_file_loc']}, "
        f"commands={m['commands_file_loc']}/{ceilings['max_commands_file_loc']}, "
        f"control_socket={m['control_socket_file_loc']}/{ceilings['max_control_socket_file_loc']}, "
        f"unsafe={m['workspace_unsafe']}/{ceilings['max_workspace_unsafe']} "
        f"({m['workspace_unsafe_files']}/{ceilings['max_workspace_unsafe_files']} files, "
        f"macos_sys={m['macos_sys_unsafe']}/{ceilings['max_macos_sys_unsafe']}) "
        f"[scanned {m['scanned_rs_files']} .rs files]"
    )
    for hint in hints:
        print(f"  {hint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
