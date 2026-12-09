#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python3 - "$ROOT_DIR" "$@" <<'PY'
import copy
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

    checks = [
        ("service_id", manifest.get("service_id"), "speak"),
        ("display_name vs Info.plist", manifest.get("display_name"), plist_display_name),
        ("binary_path vs Info.plist", manifest.get("binary_path"), f"Contents/MacOS/{plist_exec}"),
        ("direct_socket vs Info.plist", manifest.get("direct_socket"), plist_socket),
        ("config_file", manifest.get("config_file"), "speak.toml"),
        ("config_schema_path", manifest.get("config_schema_path"), "speak.schema.json"),
        ("ui_surface.surface", manifest.get("ui_surface", {}).get("surface"), "speak"),
        ("default_policy_tier", manifest.get("default_policy_tier"), "off"),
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


def check_bundle(root_dir: Path, app_bundle: Path, check_tamper: bool) -> list[str]:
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
    ]
    for label, bad_doc in negative_schema_cases:
        if not validate_schema(schema, schema, bad_doc):
            errors.append(f"self-test failed: schema validator accepted invalid case {label!r}")

    drifted_kc = copy.deepcopy(manifest)
    drifted_kc["purge_metadata"]["keychain_service"] = "dev.example.wrong"
    if not check_sync(root_dir, drifted_kc):
        errors.append("self-test failed: sync checker accepted drifted keychain_service")

    drifted_bid = copy.deepcopy(manifest)
    drifted_bid["purge_metadata"]["bundle_id"] = "dev.example.wrong"
    if not check_sync(root_dir, drifted_bid):
        errors.append("self-test failed: sync checker accepted drifted bundle_id")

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
        all_errors.extend(check_bundle(root_dir, bundle_path, check_tamper))

    if all_errors:
        for err in all_errors:
            sys.stderr.write(f"MANIFEST VALIDATION ERROR: {err}\n")
        return 1

    print("==> Component manifest validation passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY
