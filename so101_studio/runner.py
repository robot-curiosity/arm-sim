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

"""Planning and execution of SO-101 macros.

Two phases, deliberately separated:

  plan()     turns a macro into every joint configuration it will ever command, and
             validates all of them. Touches no hardware.
  execute()  replays that plan in real time against an ArmLink.

Nothing moves until planning has succeeded for the entire macro, so a fault in the
last step of the last repeat stops the first step from ever being sent. This is the
same abort-and-move-nothing rule the CLI scripts use, and the reason planning is not
allowed to be lazy.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import motion
from arm import ArmLink, ForceSettings, grip_hold_angle, grip_stalled
from chain import Chain
from motion import MotionLimits, ProfileError, ShaperSettings
from state import ARM_JOINTS, Macro, Pose

N_ARM = len(ARM_JOINTS)
JAW = N_ARM  # index of the gripper in a joint vector


class PreflightError(Exception):
    """The macro cannot be run. Carries the step it failed on."""

    def __init__(self, message: str, step_index: int = -1, iteration: int = 0):
        super().__init__(message)
        self.message = message
        self.step_index = step_index
        self.iteration = iteration


@dataclass
class Leg:
    """One executable segment of a plan."""

    step_index: int  # index into macro.steps
    iteration: int  # which repeat, 0-based
    kind: str
    label: str
    waypoints: list[np.ndarray] = field(default_factory=list)
    seconds: float = 0.0  # wait only
    jaw_target: float | None = None  # grip only
    jaw_from: float = 0.0  # grip only: jaw angle the leg starts from
    stop_if_empty: bool = False

    @property
    def closing(self) -> bool:
        """Whether this grip narrows the jaws. Only a close can fail to find an
        object; an open that reaches its angle has simply succeeded."""
        return self.jaw_target is not None and self.jaw_target < self.jaw_from


@dataclass
class Plan:
    legs: list[Leg]
    q_start: np.ndarray
    tolerated: set[tuple[str, str]]
    fps: float = 30.0
    warnings: list[str] = field(default_factory=list)

    @property
    def total_waypoints(self) -> int:
        return sum(len(leg.waypoints) for leg in self.legs)

    @property
    def duration_s(self) -> float:
        moving = self.total_waypoints / max(1e-9, self.fps)
        waiting = sum(leg.seconds for leg in self.legs if leg.kind == "wait")
        return moving + waiting


@dataclass
class RunEvent:
    kind: str  # step_start | progress | step_done | note | done | aborted
    message: str = ""
    step_index: int = -1
    iteration: int = 0
    q: np.ndarray | None = None
    fraction: float = 0.0


def plan(
    macro: Macro,
    poses: dict[str, Pose],
    chain: Chain,
    q_start: np.ndarray,
    fps: float = 30.0,
    check_self_collision: bool = True,
    table_z: float | None = None,
    table_margin: float = 0.02,
    limits: MotionLimits | None = None,
    shaper: ShaperSettings | None = None,
) -> Plan:
    """Expand a macro into validated waypoints. Raises PreflightError if any
    configuration along the way is unsafe."""
    problems = macro.validate(set(poses))
    if problems:
        raise PreflightError("; ".join(problems))

    limits = limits or MotionLimits()
    limits.validate()

    shaper = shaper or ShaperSettings()
    shaper.validate()
    impulses = motion.shaper_impulses(shaper) if shaper.enabled else None
    bounds = [chain.joint_limits()[j] for j in ARM_JOINTS] if check_self_collision else None

    q_start = np.asarray(q_start, dtype=float).copy()

    # A parked arm rests links against each other by design. Contacts already present
    # before anything moves are tolerated; only new ones abort. Without this, a folded
    # arm can never begin a macro.
    tolerated = chain.collisions(q_start[:N_ARM]) if check_self_collision else set()

    legs: list[Leg] = []
    warnings: list[str] = []
    q = q_start.copy()

    for iteration in range(macro.repeat):
        for step_index, step in enumerate(macro.steps):
            if step.kind == "wait":
                legs.append(Leg(step_index, iteration, "wait", step.describe(), seconds=step.seconds))
                continue

            if step.kind == "goto":
                target = np.array(poses[step.pose].as_vector(), dtype=float)
                # The jaws hold whatever they are currently doing. Replaying the jaw
                # angle recorded with the pose would drop a carried object the moment
                # a leg starts.
                target[JAW] = q[JAW]
                duration = step.duration
                jaw_target = None
            else:  # grip
                target = q.copy()
                target[JAW] = step.jaw_target()
                duration = step.duration
                jaw_target = target[JAW]

            # A duration is a request. If honouring it would need the arm driven past
            # a limit the leg is stretched instead, because the alternative is asking
            # the servos for something they answer with an overshoot.
            travel = float(np.abs(target - q).max())
            needed = motion.min_duration(travel, limits)
            if needed > duration + 1e-9:
                warnings.append(
                    f"'{step.describe()}' stretched {duration:g}s → {needed:.2f}s to stay within limits"
                )
                duration = needed

            # Ceiling, not rounding. Rounding down shortens the leg below the duration
            # the limits just demanded, which puts the peak back over the ceiling by a
            # hair — the arithmetic must not undo its own safeguard.
            n_steps = max(1, int(np.ceil(duration * fps - 1e-9)))
            scale = motion.scaling(n_steps, limits.smooth)

            if impulses is not None:
                # Shaping lengthens the leg by one shaper. It is a moving average with
                # non-negative weights, so it can only lower the peaks the limits above
                # were protecting — the stretch never has to be redone.
                scale = motion.shape_scaling(scale, *impulses, fps)
                n_steps = len(scale)
            duration = n_steps / fps
            waypoints = []
            for i in range(1, n_steps + 1):
                alpha = float(scale[i - 1])
                q_i = (1.0 - alpha) * q + alpha * target

                if check_self_collision:
                    new = chain.collisions(q_i[:N_ARM]) - tolerated
                    if new:
                        names = ", ".join(f"{a}/{b}" for a, b in sorted(new)[:3])
                        raise PreflightError(
                            f"self-collision {int(alpha * 100)}% through '{step.describe()}': {names}",
                            step_index,
                            iteration,
                        )

                if table_z is not None:
                    below = chain.below_table(q_i[:N_ARM], table_z, table_margin)
                    if below is not None:
                        raise PreflightError(
                            f"{int(alpha * 100)}% through '{step.describe()}': {below}",
                            step_index,
                            iteration,
                        )

                waypoints.append(q_i)

            # Measure what actually came out. Everything above is arithmetic that can
            # be wrong; this is the part that refuses to hand a bad leg to the arm.
            try:
                warnings.extend(
                    motion.check(
                        waypoints, q, target, duration, fps, limits, bounds,
                        step.describe(), list(ARM_JOINTS),
                    )
                )
            except ProfileError as exc:
                raise PreflightError(str(exc), step_index, iteration) from exc

            legs.append(
                Leg(
                    step_index,
                    iteration,
                    step.kind,
                    step.describe(),
                    waypoints=waypoints,
                    jaw_target=jaw_target,
                    jaw_from=float(q[JAW]),
                    stop_if_empty=step.stop_if_empty,
                )
            )
            q = target.copy()

    total = sum(len(leg.waypoints) for leg in legs)
    if total > motion.MAX_PLAN_WAYPOINTS:
        raise PreflightError(
            f"plan is {total} waypoints, over the {motion.MAX_PLAN_WAYPOINTS} cap — "
            f"reduce the repeat count or the durations"
        )

    return Plan(legs=legs, q_start=q_start, tolerated=tolerated, warnings=warnings, fps=fps)


def execute(
    plan_: Plan,
    arm: ArmLink,
    stop: threading.Event | None = None,
    time_scale: float = 1.0,
    force: ForceSettings | None = None,
) -> Iterator[RunEvent]:
    """Replay a plan in real time. Yields events for the UI to display.

    `stop` is checked between every waypoint, so a halt takes at most one tick.
    """
    stop = stop or threading.Event()
    force = force or ForceSettings()
    force.validate()
    dt = 1.0 / (plan_.fps * max(0.01, time_scale))
    done_waypoints = 0
    total = max(1, plan_.total_waypoints)

    # Planning bakes the jaw angle it *asked* for into every later waypoint. Once the
    # jaws stall on an object that angle is unreachable, so replaying it means the
    # servo strains against the object for the rest of the run and beyond. From the
    # stall onward the jaw is commanded to where it actually got to instead.
    jaw_hold: float | None = None

    for leg in plan_.legs:
        if stop.is_set():
            yield RunEvent("aborted", "stopped", leg.step_index, leg.iteration)
            return

        yield RunEvent("step_start", leg.label, leg.step_index, leg.iteration)

        # A grip commands the jaw itself, so it clears any hold left by an earlier
        # stall. Without this the first stall would pin the jaws for the whole macro
        # and every later grip would silently do nothing.
        if leg.kind == "grip":
            jaw_hold = None

        if leg.kind == "wait":
            deadline = time.perf_counter() + leg.seconds / max(0.01, time_scale)
            while time.perf_counter() < deadline:
                if stop.is_set():
                    yield RunEvent("aborted", "stopped", leg.step_index, leg.iteration)
                    return
                time.sleep(min(0.02, max(0.0, deadline - time.perf_counter())))
            yield RunEvent("step_done", leg.label, leg.step_index, leg.iteration, arm.read())
            continue

        for q_i in leg.waypoints:
            if stop.is_set():
                yield RunEvent("aborted", "stopped", leg.step_index, leg.iteration)
                return
            t0 = time.perf_counter()
            if jaw_hold is not None:
                q_i = q_i.copy()
                q_i[JAW] = jaw_hold
            arm.write(q_i)
            done_waypoints += 1
            yield RunEvent(
                "progress",
                "",
                leg.step_index,
                leg.iteration,
                q_i,
                fraction=done_waypoints / total,
            )
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))

        reached = arm.read()

        if leg.kind == "grip" and leg.jaw_target is not None:
            if arm.is_simulated:
                if leg.stop_if_empty:
                    # There is no stall signal without servos pushing against a real
                    # object. Saying so beats silently passing the check.
                    yield RunEvent(
                        "note",
                        "grab check skipped — needs hardware",
                        leg.step_index,
                        leg.iteration,
                    )
            else:
                # Easing off is about servo current, so it applies to any stall in
                # either direction — jaws that cannot quite reach their open angle
                # strain exactly as hard as jaws holding an object.
                holding = grip_stalled(leg.jaw_target, float(reached[JAW]), force.guard_deg)
                if holding:
                    # Immediately, not just for the legs that follow: a macro ending on
                    # its grip would otherwise strain for as long as the arm is powered.
                    jaw_hold = grip_hold_angle(leg.jaw_target, float(reached[JAW]), force.hold_deg)
                    eased = reached.copy()
                    eased[JAW] = jaw_hold
                    arm.write(eased)
                    yield RunEvent(
                        "note",
                        f"jaws stopped at {reached[JAW]:.1f}° — holding at {jaw_hold:.1f}°",
                        leg.step_index,
                        leg.iteration,
                    )
                else:
                    jaw_hold = None  # jaws move freely; the planned angle is reachable

                if leg.stop_if_empty and not leg.closing:
                    # Guarding an opening command is meaningless: there is nothing to
                    # fail to grab, and reaching the angle is success. Saying so beats
                    # aborting a macro that did exactly what it was told.
                    yield RunEvent(
                        "note",
                        f"grab check ignored — '{leg.label}' opens the jaws",
                        leg.step_index,
                        leg.iteration,
                    )
                elif leg.stop_if_empty and not holding:
                    yield RunEvent(
                        "aborted",
                        f"jaws closed to {reached[JAW]:.1f}° — nothing there",
                        leg.step_index,
                        leg.iteration,
                    )
                    return

        yield RunEvent("step_done", leg.label, leg.step_index, leg.iteration, reached)

    yield RunEvent("done", "macro finished", q=arm.read(), fraction=1.0)
