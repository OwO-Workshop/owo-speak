#!/bin/bash
# Regenerates the OwO Speak app icon from .owo-spec/assets/product-icons/png/owo-speak.png (zero deps: sips + iconutil).
# Usage: ./scripts/make-icon.sh [output.icns]   (default: bundle/OwO-Speak.icns; relative paths resolve from the repo root)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
OUT_ICNS="${1:-$ROOT_DIR/bundle/OwO-Speak.icns}"
SRC_PNG="$ROOT_DIR/.owo-spec/assets/product-icons/png/owo-speak.png"

if [ ! -f "$SRC_PNG" ]; then
  echo "ERROR: canonical Figma icon missing: $SRC_PNG" >&2
  exit 1
fi

mkdir -p "$ROOT_DIR/target"
WORK_DIR="$(mktemp -d "$ROOT_DIR/target/.icon-XXXXXX")"
chmod 0700 "$WORK_DIR"
trap 'rm -rf "$WORK_DIR"' EXIT
ICONSET="$WORK_DIR/OwO-Speak.iconset"
mkdir -p "$ICONSET"

echo "==> Rendering and verifying iconset PNGs from .owo-spec/assets/product-icons/png/owo-speak.png"
for entry in 16x16:16 16x16@2x:32 32x32:32 32x32@2x:64 128x128:128 128x128@2x:256 256x256:256 256x256@2x:512 512x512:512 512x512@2x:1024; do
  name="icon_${entry%%:*}.png"
  want="${entry##*:}"
  if [ "$want" = "1024" ]; then
    cp "$SRC_PNG" "$ICONSET/$name"
  else
    sips -s format png -z "$want" "$want" "$SRC_PNG" --out "$ICONSET/$name" >/dev/null
  fi
  got="$(sips -g pixelWidth -g pixelHeight "$ICONSET/$name" | awk '/pixel(Width|Height)/ {print $2}' | sort -u)"
  if [ "$got" != "$want" ]; then
    echo "ERROR: $name is ${got}px, expected ${want}x${want}" >&2
    exit 1
  fi
done

echo "==> Packing $OUT_ICNS"
iconutil -c icns -o "$WORK_DIR/out.icns" "$ICONSET"
mv -f "$WORK_DIR/out.icns" "$OUT_ICNS"
