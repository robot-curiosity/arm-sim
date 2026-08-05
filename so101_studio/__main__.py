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
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Running a directory puts that directory on sys.path, so the sibling modules import
# by bare name. Repeated here so `python so101_studio/__main__.py` works too.
sys.path.insert(0, str(Path(__file__).parent))

from chain import Chain  # noqa: E402
from server import Studio, serve  # noqa: E402
from state import Library  # noqa: E402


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
    parser.add_argument("--http-port", type=int, default=8811)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-3d", action="store_true", help="Skip meshcat (2D readouts only)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser")
    args = parser.parse_args()

    urdf = Path(args.urdf)
    if not urdf.exists():
        print(
            f"URDF not found at {urdf}.\n"
            "It and the STL meshes are not in git — see SO101/README.md to re-download them.",
            file=sys.stderr,
        )
        return 1

    pairs = Path(args.collision_pairs)
    if not pairs.exists():
        print(f"note: {pairs} missing — running without self-collision checking", file=sys.stderr)

    library = Library(Path(args.poses), Path(args.macros))
    library.load()

    chain = Chain(urdf, pairs if pairs.exists() else None)

    viewer = None
    meshcat_url = ""
    if not args.no_3d:
        try:
            from viewer import Viewer

            viewer = Viewer(urdf, args.meshes, args.table_z)
            meshcat_url = viewer.url
        except Exception as exc:
            print(f"note: 3D view unavailable ({exc}) — continuing without it", file=sys.stderr)

    studio = Studio(library, chain, viewer, args.table_z, args.table_margin, args.fps)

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
