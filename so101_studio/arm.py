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

# The EEPROM ceiling that Torque_Limit sits under. Nothing here writes it -- but
# lerobot's own SO101Follower.configure() does, on every connect, setting the gripper
# to 500 (50%) "to avoid burnout". So a request for 100% gripper torque cannot be
# honoured, and saying it was would be a lie about the force the arm can apply.
MAX_TORQUE_REGISTER = "Max_Torque_Limit"

# The arm joints hold the arm up. Starve them and it sags or folds under its own
# weight, so there is a floor no setting may go under. The gripper carries nothing but
# what it is holding, so it is allowed much lower.
MIN_ARM_TORQUE_PCT = 25.0
MIN_GRIP_TORQUE_PCT = 5.0

# What the servo reports about how hard it is working.
#
# Present_Load is the servo's own effort measure, in 0.1% units of full torque, with
# bit 10 giving the direction it is pushing. It is *not* a calibrated force: it is
# duty cycle, so gearing, friction and the arm's own weight are all mixed into it.
# What makes it the right register to watch anyway is that it is the same quantity
# the servo's overload protection is comparing against Overload_Torque -- so a
# reading near that threshold is a genuine prediction of the motor dropping off the
# bus, not a guess at one.
LOAD_REGISTER = "Present_Load"
LOAD_UNITS_PER_PCT = 10.0

# Present_Current is closer to actual torque, since torque is roughly proportional to
# current. It is unsigned and counts in 6.5 mA steps. Some STS3215 firmware never
# populates it, which is why nothing depends on it and it is reported only when the
# servo actually answers with something.
CURRENT_REGISTER = "Present_Current"
CURRENT_MA_PER_UNIT = 6.5

# The servo trips when load stays above Overload_Torque for Over_Current_Protection_Time.
# Warning at this fraction of the servo's own threshold gives the reading time to be
# seen and acted on before the latch, without crying wolf at ordinary working effort.
OVERLOAD_REGISTER = "Overload_Torque"
OVERLOAD_WARN_FRACTION = 0.8

# Heat and the fault byte. Overload is often the tail end of a thermal problem, so the
# temperature is the leading indicator for the fault the load bars only predict.
TEMPERATURE_REGISTER = "Present_Temperature"
STATUS_REGISTER = "Status"

# Straight from the Feetech SDK's own getRxPacketError, which is what turned the
# servo's byte into the "[RxPacketError] Overload error!" already seen in the log.
# Read back from the Status register, the same fault is legible without waiting for a
# transaction to fail against a motor that has already left the bus.
FAULT_BITS: tuple[tuple[int, str], ...] = (
    (1, "input voltage"),
    (2, "angle sensor"),
    (4, "overheating"),
    (8, "over-current"),
    (32, "overload"),
)


def fault_names(status: int) -> tuple[str, ...]:
    """The faults a servo is reporting in its Status byte. Empty when healthy."""
    return tuple(name for bit, name in FAULT_BITS if int(status) & bit)

# Used only when a servo will not tell us its own Overload_Torque, so that a missing
# read degrades to a conservative warning rather than to no warning at all.
FALLBACK_OVERLOAD_PCT = 80.0


@dataclass(frozen=True)
class Effort:
    """How hard one servo reports it is working, right now."""

    # Signed percent of full torque. The sign is the direction of push, so a joint
    # holding a load against gravity reads consistently one way.
    load_pct: float
    # The load at which this servo's own protection will latch, read from the servo.
    overload_pct: float
    # None when the firmware does not populate Present_Current.
    current_ma: float | None = None
    temperature_c: float | None = None
    # What the servo says is wrong with it, right now. Empty when healthy.
    faults: tuple[str, ...] = ()

    @property
    def strain(self) -> float:
        """Load as a fraction of the servo's own overload threshold."""
        if self.overload_pct <= 0:
            return 0.0
        return abs(self.load_pct) / self.overload_pct

    @property
    def straining(self) -> bool:
        return self.strain >= OVERLOAD_WARN_FRACTION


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

    def read_effort(self) -> dict[str, Effort]:
        """How hard each servo reports it is working. Empty when nothing can say."""
        ...

    def torque_ceilings(self) -> dict[str, float]:
        """The torque ceiling each servo actually granted, in percent. Empty if unknown."""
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

    def read_effort(self) -> dict[str, Effort]:
        # Load is what the arm's own weight, friction and whatever it is carrying do
        # to a real motor. There is no honest number to invent for an arm that has
        # none of those, and inventing one would make a dry run look like it had
        # measured a grip it never made.
        return {}

    def torque_ceilings(self) -> dict[str, float]:
        # A ceiling is a property of a servo, and there is none here to ask.
        return {}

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
        # Read once. Overload_Torque lives in EEPROM and nothing here writes it, so
        # re-reading it on every sample would spend bus time to learn nothing.
        self._overload_pct = self._read_overload_thresholds()
        # What each servo will actually accept as a torque ceiling. Filled in by
        # apply_force, which reads the register back rather than assuming the write
        # landed whole.
        self._granted_pct: dict[str, float] = {}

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
        self._granted_pct = self._read_granted_torque()

    def _read_granted_torque(self) -> dict[str, float]:
        """What ceiling each servo actually ended up with, as a percent of full torque.

        Read back rather than assumed. Torque_Limit sits under the EEPROM
        Max_Torque_Limit, which lerobot's own configure() sets to 500 on the gripper --
        so a 100% request cannot land there. Measuring both and taking the lower of the
        two is honest whichever way a given firmware enforces the ceiling, and does not
        depend on the datasheet being right about which register wins.
        """
        try:
            granted = self.robot.bus.sync_read(TORQUE_LIMIT_REGISTER, normalize=False)
            ceiling = self.robot.bus.sync_read(MAX_TORQUE_REGISTER, normalize=False)
        except Exception:
            # Unknown is not the same as unlimited, but reporting a cap we failed to
            # read would be worse: it would put a number on screen that came from here
            # rather than from the arm.
            return {}
        out = {}
        for joint in ALL_JOINTS:
            values = [float(v) for v in (granted.get(joint), ceiling.get(joint)) if v]
            if values:
                out[joint] = min(values) / TORQUE_LIMIT_FULL * 100.0
        return out

    def torque_ceilings(self) -> dict[str, float]:
        return dict(self._granted_pct)

    def _read_overload_thresholds(self) -> dict[str, float]:
        try:
            raw = self.robot.bus.sync_read(OVERLOAD_REGISTER, normalize=False)
        except Exception:
            # A servo that will not say gets the conservative default rather than a
            # threshold of zero, which would read as "already overloaded" forever.
            return dict.fromkeys(ALL_JOINTS, FALLBACK_OVERLOAD_PCT)
        out = {}
        for joint in ALL_JOINTS:
            value = float(raw.get(joint, 0.0))
            out[joint] = value if value > 0 else FALLBACK_OVERLOAD_PCT
        return out

    def read_effort(self) -> dict[str, Effort]:
        # normalize=False throughout: none of these registers is a joint angle, and
        # putting them through the position calibration would be nonsense.
        load = self.robot.bus.sync_read(LOAD_REGISTER, normalize=False)

        # These are a bonus, not a requirement. A firmware that does not populate one
        # must not cost us the load reading that does work.
        extra = {}
        for register in (CURRENT_REGISTER, TEMPERATURE_REGISTER, STATUS_REGISTER):
            try:
                extra[register] = self.robot.bus.sync_read(register, normalize=False)
            except Exception:
                extra[register] = {}

        out: dict[str, Effort] = {}
        for joint, raw in load.items():
            ma = extra[CURRENT_REGISTER].get(joint)
            temp = extra[TEMPERATURE_REGISTER].get(joint)
            out[joint] = Effort(
                load_pct=float(raw) / LOAD_UNITS_PER_PCT,
                overload_pct=self._overload_pct.get(joint, FALLBACK_OVERLOAD_PCT),
                # A flat zero is what a firmware without current sensing reports, and
                # showing "0 mA" while the arm visibly strains would be a lie about a
                # measurement rather than an admission of a missing one.
                current_ma=None if not ma else abs(float(ma)) * CURRENT_MA_PER_UNIT,
                temperature_c=None if not temp else float(temp),
                faults=fault_names(extra[STATUS_REGISTER].get(joint) or 0),
            )
        return out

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
