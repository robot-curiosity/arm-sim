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

"""Move an SO-101 follower arm's end effector to a Cartesian target.

Coordinates are in meters, in the URDF base frame: +x forward, +y left, +z up,
origin at the base of the arm. The controlled point is `gripper_frame_link`
(between the jaws).

The whole trajectory is planned and validated before anything is sent to the
servos: if any waypoint is unreachable, self-colliding, or dips below the table,
the arm does not move at all.

Requires placo and the SO-101 URDF:

    uv sync --extra placo-dep
    # URDF + meshes from https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101

Print where the arm currently is (do this first to learn your workspace):

    uv run python scripts/so101_move_to_xyz.py --port /dev/tty.usbmodemXXXX --id my_arm --print-pose

Move to a target, treating z=0 as the table surface:

    uv run python scripts/so101_move_to_xyz.py --port /dev/tty.usbmodemXXXX --id my_arm \
        --x 0.25 --y 0.0 --z 0.15 --table-z 0.0
"""

import argparse
import time

import numpy as np

from lerobot.model import RobotKinematics
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.robot_utils import precise_sleep

# Arm joints in bus order. The gripper is excluded so the IK solver cannot open or
# close the jaws to reach a target.
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
EE_FRAME = "gripper_frame_link"

# Frames checked against the table plane. Origins only — this is a clearance check on
# these points, not full mesh-vs-table collision, so keep --table-margin generous.
TABLE_CHECK_FRAMES = [
    "lower_arm_link",
    "wrist_link",
    "gripper_link",
    "gripper_frame_link",
    "moving_jaw_so101_v1_link",
]

IK_ITERATIONS = 60


def build_kinematics(urdf_path: str, collision_pairs: str | None) -> RobotKinematics:
    kin = RobotKinematics(urdf_path=urdf_path, target_frame_name=EE_FRAME, joint_names=ARM_JOINTS)
    # Off by default in placo, so the solver would happily return out-of-range angles.
    kin.solver.enable_joint_limits(True)

    if collision_pairs is not None:
        # The raw STL meshes carry ~37k triangles per link, which makes collision-aware
        # IK take ~120 ms per solve. Convex hulls bring it under 1 ms, and a hull always
        # encloses the true mesh, so it errs toward caution.
        for geom in kin.robot.collision_model.geometryObjects:
            geom.geometry.buildConvexRepresentation(False)
            geom.geometry = geom.geometry.convex

        # Only non-adjacent link pairs. Adjacent links touch at every joint by
        # construction, so including them would make the QP infeasible everywhere.
        kin.robot.load_collision_pairs(collision_pairs)

        constraint = kin.solver.add_avoid_self_collisions_constraint()
        constraint.self_collisions_margin = 0.005  # keep 5 mm between links
        constraint.self_collisions_trigger = 0.05  # start pushing apart at 50 mm

    return kin


def read_joints(robot: SO101Follower) -> np.ndarray:
    obs = robot.get_observation()
    return np.array([float(obs[f"{j}.pos"]) for j in ARM_JOINTS + ["gripper"]])


def solve_ik(
    kin: RobotKinematics, q_arm: np.ndarray, target_pose: np.ndarray, orientation_weight: float
) -> np.ndarray:
    """Iterate the QP solver to convergence — a single solve is only one linearized step."""
    q = q_arm.copy()
    for _ in range(IK_ITERATIONS):
        q = kin.inverse_kinematics(q, target_pose, orientation_weight=orientation_weight)
    return q


def check_waypoint(
    kin: RobotKinematics,
    q_arm: np.ndarray,
    goal_xyz: np.ndarray,
    tolerance: float,
    check_self_collision: bool,
    table_z: float | None,
    table_margin: float,
    tolerated_pairs: set[tuple[str, str]] | None = None,
) -> str | None:
    """Return a human-readable reason this configuration is unsafe, or None if it is fine."""
    reached = kin.forward_kinematics(q_arm)[:3, 3]  # also refreshes the frame transforms
    error = float(np.linalg.norm(reached - goal_xyz))
    if error > tolerance:
        return f"unreachable — IK lands at {np.round(reached, 4)}, {error:.3f} m from {np.round(goal_xyz, 4)}"

    if check_self_collision:
        # A parked arm rests links against each other by design, so contacts that are
        # already present at the start are tolerated. Anything new is not.
        tolerated = tolerated_pairs or set()
        collisions = [c for c in kin.robot.self_collisions(False) if (c.bodyA, c.bodyB) not in tolerated]
        if len(collisions) > 0:
            names = ", ".join(f"{c.bodyA}/{c.bodyB}" for c in collisions[:3])
            return f"self-collision ({len(collisions)}): {names}"

    if table_z is not None:
        floor = table_z + table_margin
        for frame in TABLE_CHECK_FRAMES:
            z = float(kin.robot.get_T_world_frame(frame)[2, 3])
            if z < floor:
                return f"{frame} at z={z:.4f} is below the table clearance {floor:.4f}"

    return None


def plan_trajectory(
    kin: RobotKinematics,
    q_start: np.ndarray,
    start_pose: np.ndarray,
    goal_xyz: np.ndarray,
    n_steps: int,
    args: argparse.Namespace,
) -> list[np.ndarray]:
    """Solve and validate every waypoint up front. Raises SystemExit if any step is unsafe."""
    trajectory = []
    q_arm = q_start.copy()

    for step in range(1, n_steps + 1):
        alpha = step / n_steps
        waypoint_xyz = (1.0 - alpha) * start_pose[:3, 3] + alpha * goal_xyz
        pose = start_pose.copy()
        pose[:3, 3] = waypoint_xyz

        q_arm = solve_ik(kin, q_arm, pose, args.orientation_weight)
        problem = check_waypoint(
            kin,
            q_arm,
            waypoint_xyz,
            args.tolerance,
            not args.no_self_collision,
            args.table_z,
            args.table_margin,
        )
        if problem is not None:
            raise SystemExit(
                f"Path blocked at waypoint {step}/{n_steps} (target xyz {np.round(waypoint_xyz, 4)}): "
                f"{problem}.\nNothing was sent to the arm."
            )
        trajectory.append(q_arm.copy())

    return trajectory


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", required=True, help="Serial port of the follower arm")
    parser.add_argument(
        "--id", default=None, help="Calibration id of the follower arm (omit to use the unnamed calibration)"
    )
    parser.add_argument("--urdf", default="SO101/so101_new_calib.urdf", help="Path to the SO-101 URDF")
    parser.add_argument(
        "--collision-pairs",
        default="SO101/collision_pairs.json",
        help="JSON list of non-adjacent link pairs to check for self-collision",
    )
    parser.add_argument("--print-pose", action="store_true", help="Print current joints + EE pose, then exit")
    parser.add_argument("--x", type=float, help="Target x in meters (forward)")
    parser.add_argument("--y", type=float, help="Target y in meters (left)")
    parser.add_argument("--z", type=float, help="Target z in meters (up)")
    parser.add_argument("--gripper", type=float, default=None, help="Gripper position (leave unset to hold)")
    parser.add_argument("--duration", type=float, default=3.0, help="Seconds to reach the target")
    parser.add_argument("--fps", type=float, default=30.0, help="Control loop rate")
    parser.add_argument(
        "--no-self-collision", action="store_true", help="Disable self-collision avoidance and checking"
    )
    parser.add_argument(
        "--table-z",
        type=float,
        default=None,
        help="Height of the table surface in meters. Unset disables the table check.",
    )
    parser.add_argument(
        "--table-margin", type=float, default=0.02, help="Clearance to keep above --table-z, in meters"
    )
    parser.add_argument(
        "--orientation-weight",
        type=float,
        default=0.0,
        help="0 = position only (recommended, 5-DoF arms cannot hit arbitrary orientations). "
        "Raise it to also hold the current wrist orientation.",
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.01, help="Abort if IK cannot reach within this many meters"
    )
    parser.add_argument(
        "--limp-on-exit",
        action="store_true",
        help="Release torque when the script exits, letting the arm fall. Off by default so the arm "
        "holds the pose it just reached.",
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=0.5,
        help="Seconds to wait after the last command before measuring the final pose",
    )
    args = parser.parse_args()

    kin = build_kinematics(args.urdf, None if args.no_self_collision else args.collision_pairs)

    robot = SO101Follower(
        SO101FollowerConfig(
            port=args.port,
            id=args.id,
            use_degrees=True,
            # Otherwise the arm goes limp and drops the moment the script exits.
            disable_torque_on_disconnect=args.limp_on_exit,
        )
    )
    robot.connect()
    try:
        q_now = read_joints(robot)
        start_pose = kin.forward_kinematics(q_now[:5])

        print(f"joints (deg): {dict(zip(ARM_JOINTS + ['gripper'], np.round(q_now, 2), strict=True))}")
        print(f"end effector xyz (m): {np.round(start_pose[:3, 3], 4)}")
        if args.print_pose:
            return

        if args.x is None or args.y is None or args.z is None:
            parser.error("--x, --y and --z are all required unless --print-pose is given")

        goal_xyz = np.array([args.x, args.y, args.z], dtype=float)

        # Plan the straight Cartesian line to the goal and validate every waypoint before
        # commanding anything. Interpolating also bounds the speed, instead of jumping to
        # the goal configuration in one servo command.
        n_steps = max(1, int(args.duration * args.fps))
        t_plan = time.perf_counter()
        trajectory = plan_trajectory(kin, q_now[:5], start_pose, goal_xyz, n_steps, args)
        print(
            f"planned {len(trajectory)} waypoints in {time.perf_counter() - t_plan:.2f}s, "
            f"final joints (deg): {np.round(trajectory[-1], 2)}"
        )

        gripper = q_now[5] if args.gripper is None else args.gripper
        for q_arm in trajectory:
            t_start = time.perf_counter()
            action = {f"{j}.pos": float(v) for j, v in zip(ARM_JOINTS, q_arm, strict=True)}
            action["gripper.pos"] = float(gripper)
            robot.send_action(action)
            precise_sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t_start)))

        # Let the servos settle, otherwise the measurement catches them mid-approach.
        precise_sleep(args.settle)
        final = kin.forward_kinematics(read_joints(robot)[:5])[:3, 3]
        print(f"done. measured end effector xyz (m): {np.round(final, 4)}")
        print(f"error from target: {np.round((final - goal_xyz) * 1000, 1)} mm")
        if not args.limp_on_exit:
            print("holding position (pass --limp-on-exit to release torque instead)")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
