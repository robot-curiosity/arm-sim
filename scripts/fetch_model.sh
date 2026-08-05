#!/usr/bin/env bash
# Download the SO-101 URDF and its STL meshes from TheRobotStudio/SO-ARM100.
#
# These are ~15 MB of upstream binaries, so they are not committed here. Nothing
# in this repo runs without them.
#
#   ./scripts/fetch_model.sh
set -euo pipefail

BASE="https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/main/Simulation/SO101"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URDF="$ROOT/SO101/so101_new_calib.urdf"

mkdir -p "$ROOT/SO101/assets"
echo "fetching URDF..."
curl -sfL -o "$URDF" "$BASE/so101_new_calib.urdf"

# The URDF names its meshes as assets/<file>.stl, so read them straight out of it
# rather than keeping a second list that can drift.
count=0
for f in $(grep -o 'assets/[A-Za-z0-9_.-]*\.stl' "$URDF" | sort -u | sed 's|assets/||'); do
  curl -sfL -o "$ROOT/SO101/assets/$f" "$BASE/assets/$f"
  count=$((count + 1))
done

echo "done: URDF + $count meshes in SO101/"
