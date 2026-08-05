#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SO-101 Studio — teach poses, build macros, watch a virtual arm run them.

The arm is optional. With nothing plugged in you can still load poses, build and
edit macros, pose the virtual arm with the joint sliders, record new poses from it,
and dry-run a whole macro with full collision checking.

    uv run python so101_studio

Then connect real hardware from the UI, or pre-fill the port:

    uv run python so101_studio --port /dev/cu.usbmodemXXXX
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Running a directory puts that directory on sys.path, so the sibling modules import
# by bare name. Repeated here so `python so101_studio/__main__.py` works too.
sys.path.insert(0, str(Path(__file__).parent))

from arm import ForceError, ForceSettings  # noqa: E402
from chain import Chain  # noqa: E402
from motion import SHAPER_KINDS, MotionLimits, ProfileError, ShaperSettings  # noqa: E402
from server import Studio, serve  # noqa: E402
from state import Library  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_path(relative: str) -> Path:
    """Resolve a data file against the current directory, then the repo root.

    Without the fallback these paths depend on where you happen to be standing,
    so launching from a subdirectory fails with a confusing "URDF not found".
    Explicit paths given on the command line still win, since they arrive absolute
    or already relative to the caller's cwd.
    """
    local = Path(relative)
    return local if local.exists() else REPO_ROOT / relative


def _stale_viewers() -> list[str]:
    """PIDs of meshcat servers whose studio is gone, so they were reparented to init."""
    try:
        out = subprocess.run(
            ["ps", "-eo", "pid=,ppid=,command="], capture_output=True, text=True, timeout=5
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] == "1" and "meshcat.servers.zmqserver" in parts[2]:
            found.append(parts[0])
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", default="", help="Serial port of the follower arm (optional)")
    parser.add_argument("--id", default=None, help="Calibration id (omit for the unnamed one)")
    parser.add_argument("--urdf", default="SO101/so101_new_calib.urdf")
    parser.add_argument("--meshes", default="SO101", help="Directory the URDF's mesh paths resolve against")
    parser.add_argument("--collision-pairs", default="SO101/collision_pairs.json")
    parser.add_argument("--poses", default="SO101/poses.json")
    parser.add_argument("--macros", default="SO101/macros.json")
    parser.add_argument(
        "--table-z",
        type=float,
        default=None,
        help="Table height in meters. Unset disables the table check and plane.",
    )
    parser.add_argument("--table-margin", type=float, default=0.02)
    parser.add_argument("--fps", type=float, default=30.0, help="Waypoints per second")
    parser.add_argument("--max-vel", type=float, default=180.0, help="Joint speed ceiling, °/s")
    parser.add_argument("--max-accel", type=float, default=900.0, help="Joint accel ceiling, °/s²")
    parser.add_argument(
        "--max-jerk",
        type=float,
        default=9000.0,
        help="Joint jerk ceiling, °/s³. Lower is gentler and slower; this is the knob "
        "that trades settling time against ringing.",
    )
    parser.add_argument(
        "--guard",
        type=float,
        default=2.0,
        help="Degrees short of the commanded jaw angle that count as stalled. Smaller "
        "is more sensitive to a faint grip, and more prone to calling servo lag an object.",
    )
    parser.add_argument(
        "--grip-firmness",
        type=float,
        default=2.0,
        help="Degrees past the stall to keep commanding once the jaws stop. More is a "
        "firmer squeeze and more standing current.",
    )
    parser.add_argument(
        "--grip-torque", type=float, default=100.0, help="Gripper torque ceiling, %% of full"
    )
    parser.add_argument(
        "--arm-torque",
        type=float,
        default=100.0,
        help="Arm-joint torque ceiling, %% of full. Floored, since the arm has to hold "
        "itself up.",
    )
    parser.add_argument(
        "--shaper",
        choices=("off", *SHAPER_KINDS),
        default="off",
        help="Input shaping to cancel ringing after a move. zvd/ei keep working when a "
        "payload shifts the arm's frequency; zv is exact but only at the tuned one.",
    )
    parser.add_argument(
        "--shaper-hz", type=float, default=3.0, help="Frequency the arm rings at, Hz"
    )
    parser.add_argument(
        "--shaper-damping", type=float, default=0.08, help="Damping ratio of that ringing"
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="Disable the motion profile and interpolate straight, as before. For "
        "comparing against the smoothed motion.",
    )
    parser.add_argument("--http-port", type=int, default=8811)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-3d", action="store_true", help="Skip meshcat (2D readouts only)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser")
    args = parser.parse_args()

    urdf = data_path(args.urdf)
    meshes = data_path(args.meshes)
    if not urdf.exists():
        print(
            f"URDF not found at {urdf}.\n"
            f"It and the STL meshes are not in git. To fetch them:\n"
            f"    {REPO_ROOT / 'scripts' / 'fetch_model.sh'}",
            file=sys.stderr,
        )
        return 1

    pairs = data_path(args.collision_pairs)
    if not pairs.exists():
        print(f"note: {pairs} missing — running without self-collision checking", file=sys.stderr)

    library = Library(data_path(args.poses), data_path(args.macros))
    library.load()

    chain = Chain(urdf, pairs if pairs.exists() else None)

    viewer = None
    meshcat_url = ""
    if not args.no_3d:
        try:
            from viewer import Viewer

            viewer = Viewer(urdf, meshes, args.table_z)
            meshcat_url = viewer.url
        except Exception as exc:
            print(f"note: 3D view unavailable ({exc}) — continuing without it", file=sys.stderr)
            # meshcat runs its own server in a child process that outlives a studio
            # killed abruptly. Those orphans keep their ports, and enough of them
            # leaves none free, which surfaces only as "3D view unavailable".
            stale = _stale_viewers()
            if stale:
                print(
                    f"      {len(stale)} orphaned meshcat server(s) still holding ports. To clear:\n"
                    f"      kill {' '.join(stale)}",
                    file=sys.stderr,
                )

    try:
        limits = MotionLimits(
            vel_deg_s=args.max_vel,
            accel_deg_s2=args.max_accel,
            jerk_deg_s3=args.max_jerk,
            smooth=not args.linear,
        )
        limits.validate()
    except ProfileError as exc:
        print(f"bad motion limits: {exc}", file=sys.stderr)
        return 1

    try:
        force = ForceSettings(
            guard_deg=args.guard,
            hold_deg=args.grip_firmness,
            grip_torque_pct=args.grip_torque,
            arm_torque_pct=args.arm_torque,
        )
        force.validate()
    except ForceError as exc:
        print(f"bad grip settings: {exc}", file=sys.stderr)
        return 1

    try:
        shaper = ShaperSettings(
            enabled=args.shaper != "off",
            kind="zvd" if args.shaper == "off" else args.shaper,
            freq_hz=args.shaper_hz,
            damping=args.shaper_damping,
        )
        shaper.validate()
    except ProfileError as exc:
        print(f"bad shaper settings: {exc}", file=sys.stderr)
        return 1

    studio = Studio(
        library, chain, viewer, args.table_z, args.table_margin, args.fps, limits, force, shaper
    )

    if args.port:
        try:
            studio.connect(args.port, args.id)
        except Exception as exc:
            print(f"note: {exc}", file=sys.stderr)

    httpd = serve(studio, meshcat_url, args.host, args.http_port)
    url = f"http://{args.host}:{args.http_port}/"

    print(f"\n  SO-101 Studio  →  {url}")
    print(f"  poses: {len(library.poses)}   macros: {len(library.macros)}")
    print(f"  arm:   {'connected on ' + args.port if studio.connected else 'not connected'}")
    print(f"  3D:    {meshcat_url or 'disabled'}")
    print("\n  Ctrl-C to stop.\n")

    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(0.5), webbrowser.open(url)), daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        studio.stop_run()
        # Leaves the arm holding position rather than dropping it.
        studio.disconnect()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
