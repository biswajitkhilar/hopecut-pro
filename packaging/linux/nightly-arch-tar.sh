#!/usr/bin/env bash
# Stage the HopeCUT Pro Nightly-only handoff for the Arch packager.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
source_tree="$1"
work="$2"
destination="$3"
basename="$4"
stage="$work/$basename"

mkdir -p "$work"
cp -R "$source_tree" "$stage"
mkdir "$stage/bin/.hopecut-pro-nightly"
mv "$stage/bin/hopecut-pro" "$stage/bin/.hopecut-pro-nightly/hopecut-pro"
cp "$here/nightly-arch-launch.sh" "$stage/bin/hopecut-pro"
chmod 755 "$stage/bin/hopecut-pro"
tar -C "$work" -czf "$destination/$basename.tar.gz" "$basename"
echo "wrote $destination/$basename.tar.gz"
