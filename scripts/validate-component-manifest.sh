#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python3 - "$ROOT_DIR" "$@" <<'PY'
import copy
import hashlib
import json
import os
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


def resolve_ref(root_schema: dict, ref: str) -> dict:
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported $ref: {ref}")
    node = root_schema
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def validate_schema(root_schema: dict, schema: dict, value, path: str = "$") -> list[str]:
    errors: list[str] = []
    if "$ref" in schema:
        target = resolve_ref(root_schema, schema["$ref"])
        merged = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
        return validate_schema(root_schema, merged, value, path)

    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum {schema['enum']!r}")

    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, dict):
            return errors + [f"{path}: expected object, got {type(value).__name__}"]
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required property {req!r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    errors.append(f"{path}: unexpected property {key!r}")
        for key, prop_schema in props.items():
            if key in value:
                errors.extend(validate_schema(root_schema, prop_schema, value[key], f"{path}.{key}"))
    elif expected_type == "string":
        if not isinstance(value, str):
            return errors + [f"{path}: expected string, got {type(value).__name__}"]
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append(f"{path}: {value!r} does not match pattern {schema['pattern']!r}")
    elif expected_type == "boolean":
        if not isinstance(value, bool):
            return errors + [f"{path}: expected boolean, got {type(value).__name__}"]
    elif expected_type == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            return errors + [f"{path}: expected integer, got {type(value).__name__}"]

    if "not" in schema:
        sub_schema = dict(schema["not"])
        if "type" not in sub_schema and expected_type is not None:
            sub_schema["type"] = expected_type
        if not validate_schema(root_schema, sub_schema, value, path):
            errors.append(f"{path}: value {value!r} violated 'not' constraint")

    return errors


def extract_regex(path: Path, pattern: str, label: str) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        raise ValueError(f"failed to extract {label} from {path}")
    return m.group(1)


def check_sync(root_dir: Path, manifest: dict) -> list[str]:
    errors: list[str] = []

    plist_path = root_dir / "bundle" / "OwO-Speak.Info.plist"
    with plist_path.open("rb") as f:
        plist = plistlib.load(f)

    plist_bundle_id = plist["CFBundleIdentifier"]
    plist_display_name = plist["CFBundleDisplayName"]
    plist_exec = plist["CFBundleExecutable"]
    plist_socket = plist["OwOComponent"]["ControlSocketPath"]

    crypto_path = root_dir / "crates" / "owo-core" / "src" / "crypto.rs"
    crypto_kc_service = extract_regex(
        crypto_path,
        r'^pub const DEFAULT_KEYCHAIN_SERVICE:\s*&str\s*=\s*"([^"]+)";',
        "DEFAULT_KEYCHAIN_SERVICE",
    )
    crypto_kc_transcript = extract_regex(
        crypto_path,
        r'^pub const DEFAULT_KEYCHAIN_ACCOUNT:\s*&str\s*=\s*"([^"]+)";',
        "DEFAULT_KEYCHAIN_ACCOUNT",
    )
    crypto_kc_feedback = extract_regex(
        crypto_path,
        r'^pub const DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT:\s*&str\s*=\s*"([^"]+)";',
        "DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT",
    )

    uninstall_path = root_dir / "scripts" / "uninstall.sh"
    uninstall_bundle_id = extract_regex(
        uninstall_path, r'^APP_BUNDLE_ID="([^"]+)"$', "APP_BUNDLE_ID"
    )
    uninstall_kc_service = extract_regex(
        uninstall_path, r'^KEYCHAIN_SERVICE="([^"]+)"$', "KEYCHAIN_SERVICE"
    )
    uninstall_kc_transcript = extract_regex(
        uninstall_path, r'^KEYCHAIN_ACCOUNT_TRANSCRIPT="([^"]+)"$', "KEYCHAIN_ACCOUNT_TRANSCRIPT"
    )
    uninstall_kc_feedback = extract_regex(
        uninstall_path, r'^KEYCHAIN_ACCOUNT_FEEDBACK="([^"]+)"$', "KEYCHAIN_ACCOUNT_FEEDBACK"
    )

    owo_ctl_lib = root_dir / ".owo-spec" / "crates" / "owo-ctl" / "src" / "lib.rs"
    owo_ctl_protocol_version = extract_regex(
        owo_ctl_lib,
        r'^pub const PROTOCOL_VERSION_STR:\s*&str\s*=\s*"([^"]+)";',
        "PROTOCOL_VERSION_STR",
    )
    owo_ctl_min_protocol_version = extract_regex(
        owo_ctl_lib,
        r'^pub const MIN_PROTOCOL_VERSION_STR:\s*&str\s*=\s*"([^"]+)";',
        "MIN_PROTOCOL_VERSION_STR",
    )

    checks = [
        ("protocol_version vs owo-ctl", manifest.get("protocol_version"), owo_ctl_protocol_version),
        ("min_protocol_version vs owo-ctl", manifest.get("min_protocol_version"), owo_ctl_min_protocol_version),
        ("service_id", manifest.get("service_id"), "speak"),
        ("display_name vs Info.plist", manifest.get("display_name"), plist_display_name),
        ("binary_path vs Info.plist", manifest.get("binary_path"), f"Contents/MacOS/{plist_exec}"),
        ("direct_socket vs Info.plist", manifest.get("direct_socket"), plist_socket),
        ("config_file", manifest.get("config_file"), "speak.toml"),
        ("config_schema_path", manifest.get("config_schema_path"), "speak.schema.json"),
        ("ui_surface.surface", manifest.get("ui_surface", {}).get("surface"), "speak"),
        ("default_policy_tier", manifest.get("default_policy_tier"), "allow"),
        ("purge_metadata.runtime_dir", manifest.get("purge_metadata", {}).get("runtime_dir"), "speak"),
        ("purge_metadata.bundle_id vs Info.plist", manifest.get("purge_metadata", {}).get("bundle_id"), plist_bundle_id),
        ("purge_metadata.bundle_id vs uninstall.sh", manifest.get("purge_metadata", {}).get("bundle_id"), uninstall_bundle_id),
        ("purge_metadata.keychain_service vs crypto.rs", manifest.get("purge_metadata", {}).get("keychain_service"), crypto_kc_service),
        ("purge_metadata.keychain_service vs uninstall.sh", manifest.get("purge_metadata", {}).get("keychain_service"), uninstall_kc_service),
        ("purge_metadata.tcc_reset", manifest.get("purge_metadata", {}).get("tcc_reset"), True),
        ("cold_start.kind", manifest.get("cold_start", {}).get("kind"), "app_bundle"),
        ("cold_start.label vs Info.plist", manifest.get("cold_start", {}).get("label"), plist_bundle_id),
        ("transcript keychain account crypto.rs vs uninstall.sh", crypto_kc_transcript, uninstall_kc_transcript),
        ("feedback keychain account crypto.rs vs uninstall.sh", crypto_kc_feedback, uninstall_kc_feedback),
    ]
    for label, actual, expected in checks:
        if actual != expected:
            errors.append(f"sync mismatch ({label}): got {actual!r}, expected {expected!r}")

    speak_schema_path = root_dir / ".owo-spec" / "schemas" / "v1" / "speak.schema.json"
    if not speak_schema_path.is_file():
        errors.append(f"missing config schema file: {speak_schema_path}")
    else:
        try:
            json.loads(speak_schema_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in {speak_schema_path}: {exc}")

    return errors


def check_bundle_file(bundle_file: Path, canonical_file: Path, code_resources_text: str, rel_key: str) -> list[str]:
    errors: list[str] = []
    if not bundle_file.exists():
        return [f"missing bundled file: {bundle_file}"]
    st = os.lstat(bundle_file)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        errors.append(f"bundled file must be a regular non-symlink file: {bundle_file}")
    mode = stat.S_IMODE(st.st_mode)
    if mode != 0o644:
        errors.append(f"bundled file {bundle_file} has mode {oct(mode)}, expected 0o644")
    if bundle_file.read_bytes() != canonical_file.read_bytes():
        errors.append(f"bundled file {bundle_file} differs from canonical {canonical_file}")
    if f"<key>{rel_key}</key>" not in code_resources_text:
        errors.append(f"{rel_key} is not sealed in Contents/_CodeSignature/CodeResources")
    return errors


def check_ui_bundle_dir(app_bundle: Path, manifest: dict, code_resources_text: str) -> list[str]:
    errors: list[str] = []
    ui_surface = manifest.get("ui_surface")
    if not isinstance(ui_surface, dict):
        return ["missing ui_surface object in manifest"]

    raw_bundle_dir = ui_surface.get("bundle_dir")
    if not isinstance(raw_bundle_dir, str) or not raw_bundle_dir.strip():
        return ["missing or empty ui_surface.bundle_dir in manifest"]

    raw_bundle_dir = raw_bundle_dir.strip()
    if raw_bundle_dir.startswith("/") or "\\" in raw_bundle_dir:
        return [f"ui_surface.bundle_dir must be a relative POSIX path: {raw_bundle_dir!r}"]

    parts = [p for p in raw_bundle_dir.split("/") if p != ""]
    if any(p in (".", "..") for p in parts) or len(parts) < 3 or parts[:2] != ["Contents", "Resources"]:
        return [f"ui_surface.bundle_dir must be a safe path under Contents/Resources/: {raw_bundle_dir!r}"]

    cur = app_bundle
    for part in parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            return [f"missing ui_surface.bundle_dir component: {cur}"]
        except OSError as exc:
            return [f"failed to stat ui_surface.bundle_dir component {cur}: {exc}"]
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return [f"ui_surface.bundle_dir component must be a real non-symlink directory: {cur}"]
        if stat.S_IMODE(st.st_mode) & 0o002:
            return [f"ui_surface.bundle_dir component must not be world-writable: {cur}"]

    ui_dir = cur
    contents_dir = app_bundle / "Contents"
    found_files: dict[str, Path] = {}

    def walk_dir(directory: Path) -> None:
        for entry in sorted(os.scandir(directory), key=lambda e: e.name):
            entry_path = Path(entry.path)
            st = os.lstat(entry_path)
            if stat.S_ISLNK(st.st_mode):
                errors.append(f"symlink not allowed inside ui_surface.bundle_dir: {entry_path}")
                continue
            if entry.name.startswith(".") or not re.fullmatch(r"[A-Za-z0-9._-]+", entry.name):
                errors.append(f"disallowed entry name inside ui_surface.bundle_dir: {entry_path}")
                continue
            if stat.S_ISDIR(st.st_mode):
                mode = stat.S_IMODE(st.st_mode)
                if mode & 0o002:
                    errors.append(f"directory inside ui_surface.bundle_dir must not be world-writable: {entry_path}")
                walk_dir(entry_path)
            elif stat.S_ISREG(st.st_mode):
                mode = stat.S_IMODE(st.st_mode)
                if mode != 0o644:
                    errors.append(f"ui bundle file {entry_path} has mode {oct(mode)}, expected 0o644")
                rel_to_ui = entry_path.relative_to(ui_dir).as_posix()
                found_files[rel_to_ui] = entry_path
                rel_to_contents = entry_path.relative_to(contents_dir).as_posix()
                if f"<key>{rel_to_contents}</key>" not in code_resources_text:
                    errors.append(f"{rel_to_contents} is not sealed in Contents/_CodeSignature/CodeResources")
            else:
                errors.append(f"unsupported non-regular entry inside ui_surface.bundle_dir: {entry_path}")

    walk_dir(ui_dir)

    if not found_files:
        errors.append(f"ui_surface.bundle_dir is empty: {ui_dir}")
        return errors

    bm_path = found_files.get("bundle-manifest.json")
    if bm_path is None:
        errors.append(f"missing bundle-manifest.json inside {ui_dir}")
        return errors

    try:
        bm = json.loads(bm_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid bundle-manifest.json in {ui_dir}: {exc}")
        return errors

    if not isinstance(bm, dict):
        errors.append("bundle-manifest.json must be a JSON object")
        return errors
    if bm.get("schemaVersion") != 1:
        errors.append(f"bundle-manifest.json schemaVersion must be 1, got {bm.get('schemaVersion')!r}")
    expected_surface = ui_surface.get("surface")
    if bm.get("surface") != expected_surface:
        errors.append(f"bundle-manifest.json surface mismatch: got {bm.get('surface')!r}, expected {expected_surface!r}")
    if not isinstance(bm.get("version"), str) or not bm["version"].strip():
        errors.append("bundle-manifest.json version must be a non-empty string")
    if bm.get("entry") != "index.html":
        errors.append(f"bundle-manifest.json entry must be 'index.html', got {bm.get('entry')!r}")

    bm_files = bm.get("files")
    if not isinstance(bm_files, dict) or not bm_files:
        errors.append("bundle-manifest.json files must be a non-empty object")
        return errors
    if "index.html" not in bm_files:
        errors.append("bundle-manifest.json files missing required 'index.html' entry")

    for rel_path in sorted(found_files):
        if rel_path != "bundle-manifest.json" and rel_path not in bm_files:
            errors.append(f"unlisted file inside ui_surface.bundle_dir (not in bundle-manifest.json): {rel_path}")

    for rel_path, meta in bm_files.items():
        if rel_path not in found_files:
            errors.append(f"bundle-manifest.json lists missing file: {rel_path}")
            continue
        if not isinstance(meta, dict):
            errors.append(f"bundle-manifest.json entry for {rel_path!r} must be an object")
            continue
        data = found_files[rel_path].read_bytes()
        actual_sha = hashlib.sha256(data).hexdigest()
        expected_bytes = meta.get("bytes")
        if isinstance(expected_bytes, bool) or expected_bytes != len(data):
            errors.append(f"bundle-manifest.json byte length mismatch for {rel_path}: {expected_bytes!r} != {len(data)}")
        if meta.get("sha256") != actual_sha:
            errors.append(f"bundle-manifest.json sha256 mismatch for {rel_path}")

    return errors


def check_bundle(root_dir: Path, app_bundle: Path, manifest: dict, check_tamper: bool) -> list[str]:
    errors: list[str] = []
    code_resources = app_bundle / "Contents" / "_CodeSignature" / "CodeResources"
    if not code_resources.is_file():
        return [f"missing CodeResources signature file: {code_resources}"]
    cr_text = code_resources.read_text(encoding="utf-8", errors="replace")

    errors.extend(
        check_bundle_file(
            app_bundle / "Contents" / "Resources" / "owo-component.json",
            root_dir / "bundle" / "owo-component.json",
            cr_text,
            "Resources/owo-component.json",
        )
    )
    errors.extend(
        check_bundle_file(
            app_bundle / "Contents" / "Resources" / "speak.schema.json",
            root_dir / ".owo-spec" / "schemas" / "v1" / "speak.schema.json",
            cr_text,
            "Resources/speak.schema.json",
        )
    )
    errors.extend(check_ui_bundle_dir(app_bundle, manifest, cr_text))

    verify = subprocess.run(
        ["codesign", "--verify", "--deep", "--strict", str(app_bundle)],
        capture_output=True,
        text=True,
    )
    if verify.returncode != 0:
        errors.append(f"codesign --verify failed on {app_bundle}: {verify.stderr.strip()}")

    if check_tamper and not errors:
        target_dir = root_dir / "target"
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=".manifest-tamper-", dir=target_dir))
        os.chmod(tmp_dir, 0o700)
        try:
            copied_app = tmp_dir / app_bundle.name
            shutil.copytree(app_bundle, copied_app, symlinks=True)
            tampered = copied_app / "Contents" / "Resources" / "owo-component.json"
            tampered.write_bytes(tampered.read_bytes() + b"\n")
            tamper_res = subprocess.run(
                ["codesign", "--verify", "--deep", "--strict", str(copied_app)],
                capture_output=True,
                text=True,
            )
            if tamper_res.returncode == 0:
                errors.append("tampering with Contents/Resources/owo-component.json did NOT invalidate codesign!")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return errors


def run_self_test(root_dir: Path, schema: dict, manifest: dict) -> list[str]:
    errors: list[str] = []

    negative_schema_cases = [
        ("missing purge_metadata", {k: v for k, v in manifest.items() if k != "purge_metadata"}),
        ("unknown top-level key", {**manifest, "extra": True}),
        ("unknown purge_metadata key", {**manifest, "purge_metadata": {**manifest["purge_metadata"], "extra": 1}}),
        ("path traversal binary_path", {**manifest, "binary_path": "../evil"}),
        ("path traversal direct_socket", {**manifest, "direct_socket": "~/../control.sock"}),
        ("invalid policy tier", {**manifest, "default_policy_tier": "admin"}),
        ("wrong schema_version", {**manifest, "schema_version": 2}),
        ("malformed protocol_version short", {**manifest, "protocol_version": "2.0"}),
        ("malformed protocol_version prerelease", {**manifest, "protocol_version": "2.0.0-alpha"}),
        ("non-string protocol_version", {**manifest, "protocol_version": 2}),
        ("malformed min_protocol_version", {**manifest, "min_protocol_version": "02.0.0"}),
    ]
    for label, bad_doc in negative_schema_cases:
        if not validate_schema(schema, schema, bad_doc):
            errors.append(f"self-test failed: schema validator accepted invalid case {label!r}")

    drifted_proto = copy.deepcopy(manifest)
    drifted_proto["protocol_version"] = "1.0.0"
    if not check_sync(root_dir, drifted_proto):
        errors.append("self-test failed: sync checker accepted drifted protocol_version")

    missing_proto = {k: v for k, v in manifest.items() if k != "protocol_version"}
    if not check_sync(root_dir, missing_proto):
        errors.append("self-test failed: sync checker accepted missing protocol_version")

    drifted_kc = copy.deepcopy(manifest)
    drifted_kc["purge_metadata"]["keychain_service"] = "dev.example.wrong"
    if not check_sync(root_dir, drifted_kc):
        errors.append("self-test failed: sync checker accepted drifted keychain_service")

    drifted_bid = copy.deepcopy(manifest)
    drifted_bid["purge_metadata"]["bundle_id"] = "dev.example.wrong"
    if not check_sync(root_dir, drifted_bid):
        errors.append("self-test failed: sync checker accepted drifted bundle_id")

    target_dir = root_dir / "target"
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".manifest-selftest-", dir=target_dir))
    os.chmod(tmp_dir, 0o700)
    try:
        def make_synth_bundle(name: str, with_ui: bool = True, seal_ui: bool = True) -> tuple[Path, str]:
            app = tmp_dir / f"{name}.app"
            res = app / "Contents" / "Resources"
            res.mkdir(parents=True, exist_ok=True)
            cr_entries = [
                "<key>Resources/owo-component.json</key>",
                "<key>Resources/speak.schema.json</key>",
            ]
            if with_ui:
                ui_dir = res / "ui"
                ui_dir.mkdir(parents=True, exist_ok=True)
                os.chmod(ui_dir, 0o755)
                idx = ui_dir / "index.html"
                idx_bytes = b"<!doctype html><html data-owo-surface=\"speak\"></html>\n"
                idx.write_bytes(idx_bytes)
                os.chmod(idx, 0o644)
                bm = {
                    "schemaVersion": 1,
                    "surface": "speak",
                    "version": "0.3.2",
                    "entry": "index.html",
                    "files": {
                        "index.html": {
                            "sha256": hashlib.sha256(idx_bytes).hexdigest(),
                            "bytes": len(idx_bytes),
                        }
                    },
                }
                bm_path = ui_dir / "bundle-manifest.json"
                bm_path.write_text(json.dumps(bm, indent=2) + "\n", encoding="utf-8")
                os.chmod(bm_path, 0o644)
                if seal_ui:
                    cr_entries.append("<key>Resources/ui/index.html</key>")
                    cr_entries.append("<key>Resources/ui/bundle-manifest.json</key>")
            return app, "\n".join(cr_entries)

        good_app, good_cr = make_synth_bundle("good")
        good_errs = check_ui_bundle_dir(good_app, manifest, good_cr)
        if good_errs:
            errors.append(f"self-test failed: valid ui_surface.bundle_dir rejected: {good_errs}")

        missing_app, missing_cr = make_synth_bundle("missing", with_ui=False)
        if not check_ui_bundle_dir(missing_app, manifest, missing_cr):
            errors.append("self-test failed: missing ui_surface.bundle_dir was accepted")

        symlink_app, symlink_cr = make_synth_bundle("symlink", with_ui=False)
        outside = tmp_dir / "outside-ui"
        outside.mkdir(parents=True, exist_ok=True)
        (outside / "index.html").write_bytes(b"<!doctype html>\n")
        os.symlink(outside, symlink_app / "Contents" / "Resources" / "ui")
        if not check_ui_bundle_dir(symlink_app, manifest, symlink_cr):
            errors.append("self-test failed: symlinked ui_surface.bundle_dir was accepted")

        nested_link_app, nested_link_cr = make_synth_bundle("nested-link")
        os.symlink(outside / "index.html", nested_link_app / "Contents" / "Resources" / "ui" / "escape.html")
        nested_link_cr += "\n<key>Resources/ui/escape.html</key>"
        if not check_ui_bundle_dir(nested_link_app, manifest, nested_link_cr):
            errors.append("self-test failed: symlink inside ui_surface.bundle_dir was accepted")

        unsealed_app, unsealed_cr = make_synth_bundle("unsealed", seal_ui=False)
        if not check_ui_bundle_dir(unsealed_app, manifest, unsealed_cr):
            errors.append("self-test failed: unsealed ui_surface.bundle_dir files were accepted")

        bad_manifest = copy.deepcopy(manifest)
        bad_manifest["ui_surface"]["bundle_dir"] = "../outside-ui"
        if not check_ui_bundle_dir(good_app, bad_manifest, good_cr):
            errors.append("self-test failed: traversal ui_surface.bundle_dir was accepted")

        abs_manifest = copy.deepcopy(manifest)
        abs_manifest["ui_surface"]["bundle_dir"] = "/Contents/Resources/ui"
        if not check_ui_bundle_dir(good_app, abs_manifest, good_cr):
            errors.append("self-test failed: absolute ui_surface.bundle_dir was accepted")

        extra_app, extra_cr = make_synth_bundle("extra")
        extra_file = extra_app / "Contents" / "Resources" / "ui" / "unlisted.js"
        extra_file.write_bytes(b"// unlisted\n")
        os.chmod(extra_file, 0o644)
        extra_cr += "\n<key>Resources/ui/unlisted.js</key>"
        if not check_ui_bundle_dir(extra_app, manifest, extra_cr):
            errors.append("self-test failed: unlisted file inside ui_surface.bundle_dir was accepted")

        dot_app, dot_cr = make_synth_bundle("dotfile")
        dot_file = dot_app / "Contents" / "Resources" / "ui" / ".DS_Store"
        dot_file.write_bytes(b"junk")
        os.chmod(dot_file, 0o644)
        dot_cr += "\n<key>Resources/ui/.DS_Store</key>"
        if not check_ui_bundle_dir(dot_app, manifest, dot_cr):
            errors.append("self-test failed: dotfile inside ui_surface.bundle_dir was accepted")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return errors


def main() -> int:
    root_dir = Path(sys.argv[1])
    args = sys.argv[2:]

    bundle_path = None
    check_tamper = False
    self_test = False
    i = 0
    while i < len(args):
        if args[i] == "--bundle":
            if i + 1 >= len(args):
                sys.stderr.write("ERROR: --bundle requires an app bundle path\n")
                return 2
            bundle_path = Path(args[i + 1])
            i += 2
        elif args[i] == "--check-tamper":
            check_tamper = True
            i += 1
        elif args[i] == "--self-test":
            self_test = True
            i += 1
        else:
            sys.stderr.write(f"ERROR: unknown option: {args[i]}\n")
            return 2

    schema_path = root_dir / ".owo-spec" / "schemas" / "v1" / "component-manifest.schema.json"
    manifest_path = root_dir / "bundle" / "owo-component.json"

    if not schema_path.is_file():
        sys.stderr.write(f"ERROR: schema not found: {schema_path}\n")
        return 1
    if not manifest_path.is_file():
        sys.stderr.write(f"ERROR: manifest not found: {manifest_path}\n")
        return 1

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"ERROR: invalid JSON in {manifest_path}: {exc}\n")
        return 1

    all_errors = []
    all_errors.extend(validate_schema(schema, schema, manifest))
    all_errors.extend(check_sync(root_dir, manifest))
    if self_test:
        all_errors.extend(run_self_test(root_dir, schema, manifest))
    if bundle_path is not None:
        all_errors.extend(check_bundle(root_dir, bundle_path, manifest, check_tamper))

    if all_errors:
        for err in all_errors:
            sys.stderr.write(f"MANIFEST VALIDATION ERROR: {err}\n")
        return 1

    print("==> Component manifest validation passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY
