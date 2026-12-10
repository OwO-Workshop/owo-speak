#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Checking verbatim Apache-2.0 LICENSE"
if grep -q "certain conditions" LICENSE; then
  echo "ERROR: LICENSE contains mutated GPL wording" >&2
  exit 1
fi
if [ "$(wc -l < LICENSE | tr -d ' ')" -ne 201 ]; then
  echo "ERROR: LICENSE must be verbatim 201-line official Apache-2.0 text" >&2
  exit 1
fi

echo "==> Checking shell script syntax"
bash -n scripts/bundle-app.sh scripts/audit-zero-net.sh scripts/ci.sh scripts/comment-ratchet.sh scripts/make-icon.sh scripts/privacy-gate.sh scripts/release.sh scripts/test-uninstall.sh scripts/uninstall.sh scripts/validate-component-manifest.sh scripts/wall-clock-guard.sh

echo "==> Validating drop-in component manifest and running self-test"
./scripts/validate-component-manifest.sh --self-test

echo "==> Running uninstall.sh tests and dry-run verification"
./scripts/test-uninstall.sh

echo "==> Running comment ratchet"
./scripts/comment-ratchet.sh

echo "==> Running ADR-0004 override governance ratchet"
./scripts/check-override-ratchet.py --self-test
./scripts/check-override-ratchet.py

echo "==> Checking tests for sub-second wall-clock asserts (#113)"
./scripts/wall-clock-guard.sh

echo "==> Running ADR-0002 privacy leak gate"
./scripts/privacy-gate.sh --self-test
./scripts/privacy-gate.sh

if [ -f "Cargo.toml" ]; then
  echo "==> Running cargo fmt --check"
  cargo fmt -- --check

  echo "==> Running cargo clippy"
  cargo clippy --workspace --all-targets -- -D warnings -D clippy::let_underscore_must_use

  echo "==> Running cargo test"
  cargo test --workspace --locked

  echo "==> Running owo-speak eval (S1/S2/S3 zero-tolerance + Wispr formatting CI gates)"
  cargo run --locked -p owo-app -- eval --suite all --backend deterministic --baseline evals/baselines/ci_deterministic_v1.json

  echo "==> Verifying zero networking crates, advisories, licenses, and sources (cargo-deny)"
  if command -v cargo-deny >/dev/null 2>&1; then
    if [ ! -f "deny.toml" ]; then
      echo "ERROR: root deny.toml is missing" >&2
      exit 1
    fi
    cargo deny check advisories bans licenses sources
  elif [ "${CI:-}" = "true" ]; then
    echo "ERROR: cargo-deny is required when CI=true" >&2
    exit 1
  fi

  echo "==> Regenerating app icon from .owo-spec/assets/product-icons/png/owo-speak.png (iconset sizes + iconutil pack)"
  ./scripts/make-icon.sh "target/icon-check.icns"
  # Warning only: sips resampling may differ by a few bytes across macOS releases.
  if ! cmp -s target/icon-check.icns bundle/OwO-Speak.icns; then
    echo "WARNING: bundle/OwO-Speak.icns differs from the generator output; run ./scripts/make-icon.sh if the generator changed" >&2
  fi

  echo "==> Verifying bundle/OwO-Speak.icns corner transparency (10 RGBA PNGs, corner alpha=0, center alpha=255)"
  mkdir -p "$ROOT_DIR/target"
  ICON_ALPHA_DIR="$(mktemp -d "$ROOT_DIR/target/.icon-alpha-XXXXXX")"
  chmod 0700 "$ICON_ALPHA_DIR"
  trap 'rm -rf "$ICON_ALPHA_DIR"' EXIT
  iconutil -c iconset -o "$ICON_ALPHA_DIR/OwO-Speak.iconset" bundle/OwO-Speak.icns
  python3 - "$ICON_ALPHA_DIR/OwO-Speak.iconset" <<'PY'
import glob, os, struct, sys, zlib

iconset_dir = sys.argv[1]
pngs = sorted(glob.glob(os.path.join(iconset_dir, "*.png")))
if len(pngs) != 10:
    sys.exit(f"ERROR: expected 10 iconset PNGs in bundle/OwO-Speak.icns, found {len(pngs)}")

def unfilter_row(ftype, row, prev, bpp):
    out = bytearray(len(row))
    for i, x in enumerate(row):
        a = out[i - bpp] if i >= bpp else 0
        b = prev[i] if prev is not None else 0
        c = prev[i - bpp] if (prev is not None and i >= bpp) else 0
        if ftype == 0:
            v = x
        elif ftype == 1:
            v = (x + a) & 0xFF
        elif ftype == 2:
            v = (x + b) & 0xFF
        elif ftype == 3:
            v = (x + ((a + b) >> 1)) & 0xFF
        elif ftype == 4:
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            v = (x + pr) & 0xFF
        else:
            raise ValueError(f"unsupported PNG filter {ftype}")
        out[i] = v
    return out

for path in pngs:
    name = os.path.basename(path)
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        sys.exit(f"ERROR: {name} is not a valid PNG")
    pos, w, h, bd, ct = 8, None, None, None, None
    idat = bytearray()
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if bd != 8 or ct != 6:
        sys.exit(f"ERROR: {name} must be 8-bit RGBA (ct=6), got bd={bd}, ct={ct}")
    raw = zlib.decompress(bytes(idat))
    stride = w * 4
    cy = h // 2
    prev = None
    corner_alpha = None
    center_alpha = None
    for y in range(cy + 1):
        off = y * (stride + 1)
        row = unfilter_row(raw[off], raw[off + 1:off + 1 + stride], prev, 4)
        if y == 0:
            corner_alpha = row[3]
        if y == cy:
            center_alpha = row[(w // 2) * 4 + 3]
        prev = row
    if corner_alpha != 0:
        sys.exit(f"ERROR: {name} corner pixel (0,0) alpha={corner_alpha}, expected 0")
    if center_alpha != 255:
        sys.exit(f"ERROR: {name} center pixel ({w // 2},{cy}) alpha={center_alpha}, expected 255")
PY
  rm -rf "$ICON_ALPHA_DIR"
  trap - EXIT

  echo "==> Building OwO Speak.app bundle and running zero-network binary audit"
  ./scripts/bundle-app.sh
  BUNDLE_APP="${OWO_BUNDLE_OUT_DIR:-$ROOT_DIR/target/bundle}/OwO Speak.app"
  ./scripts/validate-component-manifest.sh --bundle "$BUNDLE_APP" --check-tamper
  BUNDLE_UNINSTALL="$BUNDLE_APP/Contents/Resources/uninstall.sh"
  test -x "$BUNDLE_UNINSTALL"
  bash -n "$BUNDLE_UNINSTALL"
fi

if [ -f "crates/owo-fetch/Cargo.toml" ]; then
  echo "==> Running cargo fmt --check (owo-fetch)"
  cargo fmt --manifest-path crates/owo-fetch/Cargo.toml -- --check

  echo "==> Running cargo clippy (owo-fetch)"
  cargo clippy --manifest-path crates/owo-fetch/Cargo.toml --all-targets -- -D warnings -D clippy::let_underscore_must_use

  echo "==> Running cargo test (owo-fetch)"
  cargo test --manifest-path crates/owo-fetch/Cargo.toml --locked

  echo "==> Verifying scoped cargo-deny policy (owo-fetch)"
  if command -v cargo-deny >/dev/null 2>&1; then
    if [ ! -f "crates/owo-fetch/deny.toml" ]; then
      echo "ERROR: crates/owo-fetch/deny.toml is missing" >&2
      exit 1
    fi
    cargo deny --manifest-path crates/owo-fetch/Cargo.toml --config crates/owo-fetch/deny.toml check advisories bans licenses sources
  elif [ "${CI:-}" = "true" ]; then
    echo "ERROR: cargo-deny is required when CI=true" >&2
    exit 1
  fi
fi

if [ -f "camera-extension/Package.swift" ]; then
  echo "==> Running swift test (camera-extension)"
  swift test --package-path "$ROOT_DIR/camera-extension"
fi

echo "==> All CI checks passed"
