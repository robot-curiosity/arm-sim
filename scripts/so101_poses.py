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

"""Teach an SO-101 poses by hand, then send it back to them.

Pose the arm physically, record it under a name, and replay it later. Replay is in
joint space, so the taught pose is reproduced exactly — position *and* claw
direction — rather than re-solved from a Cartesian point.

    # arm goes limp so you can pose it, then the pose is saved
    uv run python scripts/so101_poses.py record grasp-left --port /dev/cu.usbmodemXXXX

    uv run python scripts/so101_poses.py list --port /dev/cu.usbmodemXXXX
    uv run python scripts/so101_poses.py goto grasp-left --port /dev/cu.usbmodemXXXX

Poses are stored in SO101/poses.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from so101_move_to_xyz import ARM_JOINTS, build_kinematics, read_joints

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.robot_utils import precise_sleep

ALL_JOINTS = ARM_JOINTS + ["gripper"]


def load_library(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def save_library(path: Path, library: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(library, indent=2, sort_keys=True) + "\n")


def open_robot(args: argparse.Namespace, limp_on_exit: bool) -> SO101Follower:
    robot = SO101Follower(
        SO101FollowerConfig(
            port=args.port, id=args.id, use_degrees=True, disable_torque_on_disconnect=limp_on_exit
        )
    )
    robot.connect()
    return robot


def cmd_record(args: argparse.Namespace, kin, library: dict) -> None:
    # Released first so the arm can be posed by hand; whatever it is holding when the
    # countdown ends is what gets saved.
    robot = open_robot(args, limp_on_exit=not args.hold)
    try:
        robot.bus.disable_torque()
        print(f"Torque released. Pose the arm by hand — capturing in {args.delay:.0f}s.")
        for remaining in range(int(args.delay), 0, -1):
            print(f"  {remaining}...", end="\r", flush=True)
            precise_sleep(1.0)

        q = read_joints(robot)
        pose = kin.forward_kinematics(q[:5])
        clearance_mm = float(min(d.min_distance for d in kin.robot.distances()) * 1000.0)

        library[args.name] = {
            "joints": {j: round(float(v), 3) for j, v in zip(ALL_JOINTS, q, strict=True)},
            "ee_xyz_m": [round(float(v), 5) for v in pose[:3, 3]],
            "ee_rotation": [[round(float(v), 6) for v in row] for row in pose[:3, :3]],
            "clearance_mm": round(clearance_mm, 1),
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        save_library(args.library, library)

        xyz_cm = pose[:3, 3] * 100.0
        print(f"\nrecorded '{args.name}'")
        print(f"  joints (deg): {np.round(q, 2)}")
        print(f"  ee xyz (cm):  {np.round(xyz_cm, 1)}")
        print(f"  clearance:    {clearance_mm:.1f} mm")
        if clearance_mm < 0:
            print("  WARNING: links overlap at this pose. Replay will refuse to pass through it.")
    finally:
        robot.disconnect()


def cmd_release(args: argparse.Namespace, kin, library: dict) -> None:
    """Drop torque and leave it dropped, so the arm can be posed by hand."""
    robot = open_robot(args, limp_on_exit=True)
    try:
        robot.bus.disable_torque()
        q = read_joints(robot)
        xyz_cm = kin.forward_kinematics(q[:5])[:3, 3] * 100.0
        print(f"torque released — arm is limp at xyz (cm) {np.round(xyz_cm, 1)}")
    finally:
        robot.disconnect()


def cmd_grip(args: argparse.Namespace, kin, library: dict) -> None:
    """Move only the jaws, holding the arm still.

    Separate from `goto` so a grasp can arrive at the object first and close second,
    instead of closing on the way in.
    """
    target = {"open": args.open_value, "close": args.close_value}.get(args.name)
    if target is None:
        try:
            target = float(args.name)
        except ValueError:
            raise SystemExit(
                f"grip takes 'open', 'close', or a number in degrees, not '{args.name}'"
            ) from None

    robot = open_robot(args, limp_on_exit=args.limp_on_exit)
    try:
        leg_grip(robot, args, target)
    finally:
        robot.disconnect()


def cmd_list(args: argparse.Namespace, kin, library: dict) -> None:
    if not library:
        print(f"no poses recorded yet in {args.library}")
        return
    print(f"{'name':<20}{'x (cm)':>9}{'y (cm)':>9}{'z (cm)':>9}{'clear (mm)':>12}  recorded")
    print("-" * 78)
    for name, entry in sorted(library.items()):
        x, y, z = (v * 100.0 for v in entry["ee_xyz_m"])
        print(
            f"{name:<20}{x:>9.1f}{y:>9.1f}{z:>9.1f}{entry.get('clearance_mm', float('nan')):>12.1f}"
            f"  {entry.get('recorded_at', '')}"
        )


def leg_goto(robot, kin, args: argparse.Namespace, name: str, entry: dict) -> None:
    """One pose-to-pose leg on an already-connected robot."""
    q_goal = np.array([entry["joints"][j] for j in ALL_JOINTS], dtype=float)
    q_now = read_joints(robot)

    # The jaws hold whatever they are currently doing. Replaying the recorded jaw
    # angle would drop a carried object the moment a leg starts, since poses are
    # usually taught with the gripper open.
    if not args.use_recorded_grip:
        q_goal[5] = q_now[5]
    elif abs(q_goal[5] - q_now[5]) > 2.0:
        print(f"  note: jaws will move {q_now[5]:.1f} -> {q_goal[5]:.1f} deg during this leg")

    n_steps = max(1, int(args.duration * args.fps))

    # Straight line in joint space: no IK, so the taught configuration is reproduced
    # exactly instead of being re-derived from its Cartesian point.
    trajectory = []
    tolerated = None
    for step in range(1, n_steps + 1):
        alpha = step / n_steps
        q_step = (1.0 - alpha) * q_now + alpha * q_goal
        kin.forward_kinematics(q_step[:5])

        collisions = {(c.bodyA, c.bodyB) for c in kin.robot.self_collisions(False)}
        if tolerated is None:
            tolerated = collisions  # contacts already present at the start are allowed
        new = collisions - tolerated
        if new and not args.no_self_collision:
            names = ", ".join(f"{a}/{b}" for a, b in sorted(new)[:3])
            raise SystemExit(
                f"Path to '{name}' blocked at step {step}/{n_steps}: self-collision ({names}).\n"
                "Nothing was sent to the arm for this leg."
            )
        trajectory.append(q_step)

    start_xyz = kin.forward_kinematics(q_now[:5])[:3, 3]
    print(
        f"  from xyz (cm) {np.round(start_xyz * 100, 1)} -> '{name}' {np.round(np.array(entry['ee_xyz_m']) * 100, 1)}"
    )

    for q_step in trajectory:
        t_start = time.perf_counter()
        robot.send_action({f"{j}.pos": float(v) for j, v in zip(ALL_JOINTS, q_step, strict=True)})
        precise_sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t_start)))

    precise_sleep(args.settle)
    q_final = read_joints(robot)
    final_xyz = kin.forward_kinematics(q_final[:5])[:3, 3]
    print(f"  arrived xyz (cm) {np.round(final_xyz * 100, 2)}  jaws {q_final[5]:.1f} deg")
    print(f"  joint error (deg) {np.round(q_final - q_goal, 2)}")


def leg_grip(robot, args: argparse.Namespace, target: float) -> float:
    """Move only the jaws on an already-connected robot. Returns the final jaw angle."""
    q = read_joints(robot)
    start = q[5]
    n_steps = max(1, int(args.grip_duration * args.fps))

    for step in range(1, n_steps + 1):
        t_start = time.perf_counter()
        alpha = step / n_steps
        action = {f"{j}.pos": float(v) for j, v in zip(ARM_JOINTS, q[:5], strict=True)}
        action["gripper.pos"] = float((1.0 - alpha) * start + alpha * target)
        robot.send_action(action)
        precise_sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t_start)))

    precise_sleep(args.settle)
    final = read_joints(robot)[5]
    print(f"  jaws {start:.1f} -> {final:.1f} deg (commanded {target:.1f})")
    # A jaw that stops short of the command is holding something.
    if abs(final - target) > 2.0:
        print(f"  stopped {abs(final - target):.1f} deg short — likely gripping an object")
    return final


def resolve_step(step: str, args: argparse.Namespace, library: dict):
    """Classify a sequence step as a pose or a jaw command, without touching the robot."""
    if step in library:
        return ("goto", step)
    if step in ("open", "close"):
        return ("grip", args.open_value if step == "open" else args.close_value)
    try:
        return ("grip", float(step))
    except ValueError:
        raise SystemExit(
            f"step '{step}' is neither a recorded pose nor a jaw command.\n"
            f"Known poses: {', '.join(sorted(library)) or '(none)'}. "
            "Jaw commands: open, close, or a number in degrees."
        ) from None


def cmd_goto(args: argparse.Namespace, kin, library: dict) -> None:
    entry = library.get(args.name)
    if entry is None:
        raise SystemExit(f"no pose named '{args.name}'. Known: {', '.join(sorted(library)) or '(none)'}")
    robot = open_robot(args, limp_on_exit=args.limp_on_exit)
    try:
        leg_goto(robot, kin, args, args.name, entry)
        if not args.limp_on_exit:
            print("holding position (pass --limp-on-exit to release torque instead)")
    finally:
        robot.disconnect()


def cmd_sequence(args: argparse.Namespace, kin, library: dict) -> None:
    """Run several legs over one connection, stopping at the first problem."""
    steps = [args.name] + args.rest
    # Resolved up front so a typo in the last step cannot strand the arm mid-cycle.
    resolved = [resolve_step(s, args, library) for s in steps]
    print(f"sequence: {' -> '.join(steps)}\n")

    robot = open_robot(args, limp_on_exit=args.limp_on_exit)
    try:
        for i, ((kind, value), label) in enumerate(zip(resolved, steps, strict=True), start=1):
            print(f"[{i}/{len(steps)}] {kind} {label}")
            if kind == "goto":
                leg_goto(robot, kin, args, value, library[value])
            else:
                leg_grip(robot, args, value)
            print()
        print("sequence complete.")
        if not args.limp_on_exit:
            print("holding position (pass --limp-on-exit to release torque instead)")
    finally:
        robot.disconnect()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["record", "list", "goto", "release", "grip", "sequence"])
    parser.add_argument("name", nargs="?", help="Pose name, or first step of a sequence")
    parser.add_argument("rest", nargs="*", help="sequence: remaining steps")
    parser.add_argument("--port", required=True, help="Serial port of the follower arm")
    parser.add_argument("--id", default=None, help="Calibration id")
    parser.add_argument("--urdf", default="SO101/so101_new_calib.urdf", help="Path to the SO-101 URDF")
    parser.add_argument("--collision-pairs", default="SO101/collision_pairs.json")
    parser.add_argument("--library", type=Path, default=Path("SO101/poses.json"))
    parser.add_argument("--delay", type=float, default=5.0, help="record: seconds to pose before capture")
    parser.add_argument("--hold", action="store_true", help="record: hold torque afterwards")
    parser.add_argument("--duration", type=float, default=4.0, help="goto: seconds to reach the pose")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--settle", type=float, default=0.5)
    parser.add_argument("--no-self-collision", action="store_true")
    parser.add_argument("--limp-on-exit", action="store_true")
    parser.add_argument(
        "--use-recorded-grip",
        action="store_true",
        help="goto: drive the jaws to the angle stored with the pose. Off by default so a "
        "carried object is not released mid-sequence.",
    )
    parser.add_argument("--open-value", type=float, default=95.0, help="grip: jaw angle for 'open'")
    parser.add_argument("--close-value", type=float, default=0.0, help="grip: jaw angle for 'close'")
    parser.add_argument("--grip-duration", type=float, default=1.5, help="grip: seconds to move the jaws")
    args = parser.parse_args()

    if args.command in ("record", "goto", "grip", "sequence") and args.name is None:
        parser.error(f"{args.command} requires a pose name")

    kin = build_kinematics(args.urdf, None if args.no_self_collision else args.collision_pairs)
    library = load_library(args.library)

    {
        "record": cmd_record,
        "list": cmd_list,
        "goto": cmd_goto,
        "release": cmd_release,
        "grip": cmd_grip,
        "sequence": cmd_sequence,
    }[args.command](args, kin, library)


if __name__ == "__main__":
    main()
