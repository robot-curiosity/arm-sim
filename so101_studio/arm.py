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

"""The seam between SO-101 Studio and real hardware.

Everything above this module talks to an `ArmLink` and never imports lerobot. That
is what lets the whole app run with nothing plugged in: `NoArm` is a complete,
honest implementation of the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from state import ALL_JOINTS, ARM_JOINTS

# Below this, a commanded jaw angle and the angle actually reached count as equal.
# Above it, the servos stalled on something. Matches so101_poses.py.
GRIP_STALL_DEG = 2.0

# How far past the stall to keep commanding once the jaws have stopped moving.
#
# A Feetech servo's effort tracks the gap between the commanded angle and the real
# one. Holding an object the jaws stalled 9 degrees short of means a 9 degree gap
# that never closes, so the motor pulls hard for as long as torque is on -- long
# after the macro has finished. That is what trips its overload protection, and an
# overloaded servo latches the fault and drops off the bus entirely.
#
# Commanding a small deliberate overshoot past where the jaws actually stopped still
# grips, at a fraction of the current.
GRIP_HOLD_DEG = 2.0

# Torque_Limit lives at address 48, which is RAM: it resets on power-cycle and costs
# no EEPROM wear. Max_Torque_Limit at address 16 is the EEPROM one and is left alone,
# because a mistake there survives the reboot that would otherwise fix it.
TORQUE_LIMIT_REGISTER = "Torque_Limit"
TORQUE_LIMIT_FULL = 1000  # the register counts in 0.1% units

# The arm joints hold the arm up. Starve them and it sags or folds under its own
# weight, so there is a floor no setting may go under. The gripper carries nothing but
# what it is holding, so it is allowed much lower.
MIN_ARM_TORQUE_PCT = 25.0
MIN_GRIP_TORQUE_PCT = 5.0


class ForceError(Exception):
    """A grip or torque setting that must not be applied."""


@dataclass(frozen=True)
class ForceSettings:
    """How firmly the arm holds, and how readily it decides the jaws found something."""

    # How far short of the commanded angle counts as stalled. Smaller is more
    # sensitive: it calls "holding something" on a fainter obstruction, at the cost of
    # mistaking ordinary servo lag for an object.
    guard_deg: float = GRIP_STALL_DEG
    # How far past the stall to keep commanding. More is a firmer squeeze.
    hold_deg: float = GRIP_HOLD_DEG
    grip_torque_pct: float = 100.0
    arm_torque_pct: float = 100.0

    def validate(self) -> None:
        if not 0.1 <= self.guard_deg <= 30.0:
            raise ForceError(f"guard must be between 0.1° and 30°, got {self.guard_deg}")
        if not 0.0 <= self.hold_deg <= 15.0:
            raise ForceError(f"grip firmness must be between 0° and 15°, got {self.hold_deg}")
        if not MIN_GRIP_TORQUE_PCT <= self.grip_torque_pct <= 100.0:
            raise ForceError(
                f"grip torque must be between {MIN_GRIP_TORQUE_PCT:g}% and 100%, "
                f"got {self.grip_torque_pct}"
            )
        if not MIN_ARM_TORQUE_PCT <= self.arm_torque_pct <= 100.0:
            raise ForceError(
                f"arm torque must be between {MIN_ARM_TORQUE_PCT:g}% and 100%, "
                f"got {self.arm_torque_pct} — below that the arm cannot hold itself up"
            )


class ArmLink(Protocol):
    """A source of joint angles that can also be commanded to new ones."""

    is_simulated: bool

    def read(self) -> np.ndarray:
        """Current joint angles in degrees, in ALL_JOINTS order."""
        ...

    def write(self, q: np.ndarray) -> None:
        """Command joint angles in degrees, in ALL_JOINTS order."""
        ...

    def release_torque(self) -> None: ...

    def hold_torque(self) -> None: ...

    def apply_force(self, force: ForceSettings) -> None:
        """Push torque ceilings down to the servos."""
        ...

    def close(self) -> None: ...


class NoArm:
    """A perfectly obedient arm that exists only in memory.

    Reports back exactly what it was told, instantly. It does not pretend to model
    gravity sag, servo lag, or stalling on an object — inventing those numbers would
    make dry runs look more trustworthy than they are. Where a behaviour depends on
    real servo feedback, the runner checks `is_simulated` and says so.
    """

    is_simulated = True

    def __init__(self, q: np.ndarray | None = None):
        self._q = np.zeros(len(ALL_JOINTS)) if q is None else np.asarray(q, dtype=float).copy()
        self.torque = True

    def read(self) -> np.ndarray:
        return self._q.copy()

    def write(self, q: np.ndarray) -> None:
        self._q = np.asarray(q, dtype=float).copy()

    def release_torque(self) -> None:
        self.torque = False

    def hold_torque(self) -> None:
        self.torque = True

    def apply_force(self, force: ForceSettings) -> None:
        # A torque ceiling is a property of a servo. Pretending to honour one here
        # would make dry runs look like they had proved something they cannot.
        self.force = force

    def close(self) -> None:
        pass


class RealArm:
    """An SO-101 follower on a serial port."""

    is_simulated = False

    def __init__(self, port: str, arm_id: str | None = None):
        # Imported here so the app starts with no lerobot hardware extras installed.
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=arm_id,
                use_degrees=True,
                # The lerobot default is True, which drops the arm the instant the
                # process exits. Never that.
                disable_torque_on_disconnect=False,
            )
        )
        self.robot.connect()
        self.torque = True

    def read(self) -> np.ndarray:
        obs = self.robot.get_observation()
        return np.array([float(obs[f"{j}.pos"]) for j in ALL_JOINTS])

    def write(self, q: np.ndarray) -> None:
        self.robot.send_action({f"{j}.pos": float(v) for j, v in zip(ALL_JOINTS, q, strict=True)})

    def release_torque(self) -> None:
        self.robot.bus.disable_torque()
        self.torque = False

    def hold_torque(self) -> None:
        # A servo waking up drives to its stored goal position, not to wherever it
        # happens to be. If the arm was moved by hand while torque was off -- which is
        # the whole point of releasing it -- that goal is stale, and simply enabling
        # torque snaps the arm back to where it was last commanded. Adopt the current
        # position as the goal first, so engaging torque holds instead of moving.
        self.write(self.read())
        self.robot.bus.enable_torque()
        self.torque = True

    def apply_force(self, force: ForceSettings) -> None:
        force.validate()
        grip_raw = int(round(force.grip_torque_pct / 100.0 * TORQUE_LIMIT_FULL))
        arm_raw = int(round(force.arm_torque_pct / 100.0 * TORQUE_LIMIT_FULL))
        for joint in ARM_JOINTS:
            # normalize=False: this register counts raw 0.1% units, not joint angles.
            self.robot.bus.write(TORQUE_LIMIT_REGISTER, joint, arm_raw, normalize=False)
        self.robot.bus.write(TORQUE_LIMIT_REGISTER, "gripper", grip_raw, normalize=False)

    def close(self) -> None:
        # Re-engage first so the arm holds where it is rather than falling as the
        # connection drops.
        try:
            self.hold_torque()
        finally:
            self.robot.disconnect()


def grip_stalled(target_deg: float, reached_deg: float, guard_deg: float = GRIP_STALL_DEG) -> bool:
    """True when the jaws stopped short of the commanded angle.

    On a closing command that means something is held. The inverse — reaching the
    commanded angle exactly — means the jaws closed on air.
    """
    return abs(reached_deg - target_deg) > guard_deg


def grip_hold_angle(
    target_deg: float, reached_deg: float, hold_deg: float = GRIP_HOLD_DEG
) -> float:
    """The angle to keep commanding after the jaws stalled at `reached_deg`.

    Never past the angle originally asked for, so this can only ever reduce how hard
    the servo pulls — and only ever leaves the jaws where they physically already are,
    give or take the overshoot.
    """
    if target_deg < reached_deg:  # closing
        return max(target_deg, reached_deg - hold_deg)
    return min(target_deg, reached_deg + hold_deg)
