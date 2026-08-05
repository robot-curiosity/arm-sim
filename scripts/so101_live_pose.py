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

"""Live joint angles and end-effector position for an SO-101 follower arm.

Read-only: torque is released so the arm can be backdriven by hand, and no action
is ever sent. Use it to sanity-check that the kinematics match physical reality
before trusting any Cartesian target.

    uv run python scripts/so101_live_pose.py --port /dev/cu.usbmodemXXXX

Press Ctrl-C to stop. The arm is limp while this runs, so support it first.
"""

import argparse
import time

import numpy as np

from lerobot.model import RobotKinematics
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.robot_utils import precise_sleep

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
EE_FRAME = "gripper_frame_link"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", required=True, help="Serial port of the follower arm")
    parser.add_argument("--id", default=None, help="Calibration id (omit to use the unnamed calibration)")
    parser.add_argument("--urdf", default="SO101/so101_new_calib.urdf", help="Path to the SO-101 URDF")
    parser.add_argument(
        "--collision-pairs",
        default="SO101/collision_pairs.json",
        help="JSON list of non-adjacent link pairs to report clearance for",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Refresh rate")
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="Run for this long then exit. Omit to run until Ctrl-C. Use this when the output is "
        "captured rather than shown live, since a captured run only prints once it finishes.",
    )
    parser.add_argument(
        "--hold-torque",
        action="store_true",
        help="Keep torque enabled (arm stays rigid). Default is to release it so you can move the arm.",
    )
    parser.add_argument(
        "--limp-on-exit",
        action="store_true",
        help="Leave the arm limp when the script exits. Off by default so it holds where you left it.",
    )
    args = parser.parse_args()

    kin = RobotKinematics(urdf_path=args.urdf, target_frame_name=EE_FRAME, joint_names=ARM_JOINTS)
    # Same convex hulls the planner uses, so the clearance shown here is the number the
    # planner will judge the pose by.
    for geom in kin.robot.collision_model.geometryObjects:
        geom.geometry.buildConvexRepresentation(False)
        geom.geometry = geom.geometry.convex
    kin.robot.load_collision_pairs(args.collision_pairs)

    robot = SO101Follower(
        SO101FollowerConfig(
            port=args.port, id=args.id, use_degrees=True, disable_torque_on_disconnect=args.limp_on_exit
        )
    )
    robot.connect()
    try:
        if not args.hold_torque:
            robot.bus.disable_torque()
            print("Torque released — the arm is limp. Support it before letting go.\n")

        header = (
            f"{'pan':>8}{'lift':>8}{'elbow':>8}{'wristF':>8}{'wristR':>8}{'grip':>8}"
            f"{'x (cm)':>10}{'y (cm)':>9}{'z (cm)':>9}{'clearance':>12}"
        )
        print(header)
        print("-" * len(header))

        deadline = None if args.seconds is None else time.perf_counter() + args.seconds
        # In a captured run every sample lands as its own line, so only emit a row once the
        # arm has actually moved. Otherwise a 30 s session is hundreds of identical lines.
        streaming = args.seconds is None
        q_last = None

        while deadline is None or time.perf_counter() < deadline:
            t_start = time.perf_counter()

            obs = robot.get_observation()
            q = np.array([float(obs[f"{j}.pos"]) for j in ARM_JOINTS + ["gripper"]])
            xyz_cm = kin.forward_kinematics(q[:5])[:3, 3] * 100.0

            # Negative means the links overlap — the planner refuses to start from there.
            gap_mm = min(d.min_distance for d in kin.robot.distances()) * 1000.0
            flag = "TOUCHING" if gap_mm < 0 else ("tight" if gap_mm < 5.0 else "ok")

            moved = q_last is None or float(np.max(np.abs(q - q_last))) > 1.0
            row = (
                "".join(f"{v:>8.1f}" for v in q)
                + "".join(f"{v:>9.1f}" for v in xyz_cm)
                + f"{gap_mm:>7.1f}mm {flag:<9}"
            )
            if streaming:
                print(f"\r{row}", end="", flush=True)
            elif moved:
                print(row, flush=True)
            if moved:
                q_last = q

            precise_sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t_start)))
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        if not args.limp_on_exit:
            # Re-engage the servos where the arm currently sits, so it does not drop on exit.
            robot.bus.enable_torque()
            print("torque re-engaged — arm holds its current pose.")
        robot.disconnect()


if __name__ == "__main__":
    main()
