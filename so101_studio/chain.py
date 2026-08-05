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

"""Kinematics and self-collision for the SO-101, shared by the studio.

Consolidates what the three CLI scripts each had their own copy of.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from state import ALL_JOINTS, ARM_JOINTS

from lerobot.model import RobotKinematics

EE_FRAME = "gripper_frame_link"

# Frames checked against the table plane. Origins only, so this is a clearance check
# on a handful of points rather than full mesh-vs-table collision — keep the margin
# generous.
TABLE_CHECK_FRAMES = [
    "lower_arm_link",
    "wrist_link",
    "gripper_link",
    "gripper_frame_link",
    "moving_jaw_so101_v1_link",
]


class Chain:
    """Forward kinematics plus a self-collision check for one arm model."""

    def __init__(self, urdf_path: str | Path, collision_pairs: str | Path | None):
        self.kin = RobotKinematics(
            urdf_path=str(urdf_path), target_frame_name=EE_FRAME, joint_names=ARM_JOINTS
        )
        # Off by default in placo, which would let a solve return out-of-range angles.
        self.kin.solver.enable_joint_limits(True)
        self.has_collision = collision_pairs is not None

        if self.has_collision:
            # The raw STLs carry ~37k triangles per link, which makes each collision
            # query cost ~120 ms. Convex hulls bring it under 1 ms, and a hull always
            # encloses the true mesh, so the check errs toward caution.
            for geom in self.kin.robot.collision_model.geometryObjects:
                geom.geometry.buildConvexRepresentation(False)
                geom.geometry = geom.geometry.convex
            # Non-adjacent pairs only. Adjacent links touch at every joint by
            # construction, so including them reports collisions everywhere.
            self.kin.robot.load_collision_pairs(str(collision_pairs))

    def joint_limits(self) -> dict[str, tuple[float, float]]:
        """Per-joint (low, high) in degrees, straight from the URDF.

        The UI clamps its sliders to these so a pose recorded from the virtual arm is
        always one the real arm can actually adopt.
        """
        limits = {}
        for joint in ALL_JOINTS:
            low, high = self.kin.robot.get_joint_limits(joint)
            limits[joint] = (round(float(np.rad2deg(low)), 2), round(float(np.rad2deg(high)), 2))
        return limits

    def fk(self, q_arm_deg: np.ndarray) -> np.ndarray:
        """4x4 pose of the gripper frame. Also refreshes every frame transform."""
        return self.kin.forward_kinematics(np.asarray(q_arm_deg, dtype=float)[: len(ARM_JOINTS)])

    def ee_xyz(self, q_arm_deg: np.ndarray) -> np.ndarray:
        return self.fk(q_arm_deg)[:3, 3]

    def collisions(self, q_arm_deg: np.ndarray) -> set[tuple[str, str]]:
        """Colliding link pairs at this configuration."""
        if not self.has_collision:
            return set()
        self.fk(q_arm_deg)
        return {(c.bodyA, c.bodyB) for c in self.kin.robot.self_collisions(False)}

    def clearance_mm(self, q_arm_deg: np.ndarray) -> float | None:
        """Smallest gap between any checked pair. Negative means the links overlap."""
        if not self.has_collision:
            return None
        self.fk(q_arm_deg)
        distances = self.kin.robot.distances()
        if not distances:
            return None
        return float(min(d.min_distance for d in distances) * 1000.0)

    def below_table(self, q_arm_deg: np.ndarray, table_z: float, margin: float) -> str | None:
        """Name the first frame dipping under the table, or None if all are clear."""
        self.fk(q_arm_deg)
        floor = table_z + margin
        for frame in TABLE_CHECK_FRAMES:
            z = float(self.kin.robot.get_T_world_frame(frame)[2, 3])
            if z < floor:
                return f"{frame} at z={z:.4f} is below the table clearance {floor:.4f}"
        return None
