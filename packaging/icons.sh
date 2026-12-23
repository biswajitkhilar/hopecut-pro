#!/usr/bin/env bash
# Rebuild HopeCUT Pro icon packages with ImageMagick, Cargo and optional macOS iconutil.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/assets/app-icon"
MASTER="$DIR/hopecut-pro-icon.png"
MAC="$MASTER"
APP_ID=com.hopecut.pro
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
render() { magick "$1" -resize "${2}x${2}" "$3"; }

render "$MASTER" 1024 "$DIR/hopecut-pro-1024.png"
# Runtime window/Dock icon on macOS (apps/hopecut-pro/src/main.rs embeds it).
render "$MAC" 512 "$DIR/hopecut-pro-nightly-macos-512.png"

# Linux hicolor theme. Windows and Linux use the full-bleed tile.
for s in 16 24 32 48 64 128 256 512; do
  mkdir -p "$DIR/hicolor/${s}x${s}/apps"
  render "$MASTER" "$s" "$DIR/hicolor/${s}x${s}/apps/$APP_ID.png"
done
mkdir -p "$DIR/hicolor/scalable/apps"
cp "$DIR/hicolor/256x256/apps/$APP_ID.png" "$DIR/hopecut-pro-nightly.png"

# Web app favicon and loading image.
render "$MASTER" 128 "$ROOT/apps/hopecut-pro-web/web/favicon.png"

# Windows .ico.
ICO_PNGS=()
for s in 16 20 24 32 40 48 64 128 256; do
  render "$MASTER" "$s" "$TMP/ico-$s.png"
  ICO_PNGS+=("$TMP/ico-$s.png")
done
(cd "$ROOT" && cargo run -q -p xtask -- ico "$DIR/hopecut-pro.ico" "${ICO_PNGS[@]}")

cp "$DIR/hopecut-pro.ico" "$DIR/hopecut-pro-nightly.ico"

# macOS .icns.
if command -v iconutil >/dev/null; then
  SET="$TMP/hopecut-pro.iconset"
  mkdir -p "$SET"
  for s in 16 32 128 256 512; do
    render "$MAC" "$s" "$SET/icon_${s}x${s}.png"
    render "$MAC" $((s * 2)) "$SET/icon_${s}x${s}@2x.png"
  done
  iconutil -c icns -o "$DIR/hopecut-pro.icns" "$SET"
else
  echo "warning: iconutil not found (macOS only); hopecut-pro.icns not regenerated" >&2
fi
echo "icons written to $DIR"
