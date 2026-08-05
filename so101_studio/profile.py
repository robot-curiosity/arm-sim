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

"""How a leg gets from one configuration to the next, and proof that it is sane.

Straight interpolation walks a leg at constant speed, which means the commanded
velocity jumps from zero to full at the first waypoint and back to zero at the
last. A servo answering a velocity step overshoots and rings, and the ringing is
worst exactly where it matters: arriving at a taught pose.

So a leg is shaped by a time scaling s(t): both ends start and finish at rest, with
zero acceleration and zero jerk there too, and s never decreases in between. The
whole leg is then `q(t) = q_from + s(t) * (q_to - q_from)` -- a single scalar
shaping every joint together, so a straight line in joint space stays a straight
line and the arm cannot wander off the planned path.

Nothing here is trusted on the strength of the maths alone. `check()` re-measures
the waypoints that actually come out and refuses anything that overshoots, exceeds
a limit, stalls, or contains a non-finite number. That check is what stands between
a mistake in this file and the hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# s(tau) = 35t^4 - 84t^5 + 70t^6 - 20t^7, in numpy's highest-power-first order.
#
# The lowest-order polynomial with s(0)=0, s(1)=1 and s'=s''=s'''=0 at both ends.
# Zero jerk at the endpoints is the point of going to seventh order rather than the
# more usual fifth: a quintic still starts with a jerk step, which is audible in the
# servos and is what a "smooth" profile is normally still doing wrong.
_S = np.array([-20.0, 70.0, -84.0, 35.0, 0.0, 0.0, 0.0, 0.0])
_S1 = np.polyder(_S, 1)
_S2 = np.polyder(_S, 2)
_S3 = np.polyder(_S, 3)

# Peak of each derivative over the unit interval, measured rather than hand-derived.
# For a leg of distance D and duration T the real peaks are PEAK_* * D / T**k.
_GRID = np.linspace(0.0, 1.0, 20001)
PEAK_VEL = float(np.abs(np.polyval(_S1, _GRID)).max())  # ~2.1875
PEAK_ACC = float(np.abs(np.polyval(_S2, _GRID)).max())  # ~7.51
PEAK_JERK = float(np.abs(np.polyval(_S3, _GRID)).max())  # ~52.5

# Hard ceilings, independent of anything configurable. A tuning mistake or a bad
# distance can ask for an arbitrarily long or dense plan; these stop it becoming
# hours of motion or gigabytes of waypoints before anything is sent.
MAX_LEG_SECONDS = 120.0
MAX_PLAN_WAYPOINTS = 200_000

# How far outside the URDF's joint limits a real pose is allowed to sit. The model is
# slightly tighter than the servos, so a genuinely parked arm reads a few degrees out
# and a taught pose is by definition somewhere the arm reached. Beyond this it is not
# model imprecision any more, it is a bad number.
JOINT_LIMIT_SLACK_DEG = 15.0

# The checks below re-derive velocity, acceleration and jerk from the discrete
# waypoints by finite difference. On a short leg there are few samples and each
# difference amplifies the discretisation error of the one before, so the tolerance
# has to widen with each order. These catch a profile that is wrong by a factor;
# they are not meant to police the last few percent.
VEL_MARGIN = 1.20
ACC_MARGIN = 1.40
JERK_MARGIN = 2.00


class ProfileError(Exception):
    """A generated trajectory failed its own safety check."""


@dataclass(frozen=True)
class MotionLimits:
    """Ceilings on how hard any one joint may be driven.

    Degrees per second, per second squared, per second cubed. Lower jerk is
    gentler and slower; it is the knob that trades settling time against ringing.
    """

    vel_deg_s: float = 180.0
    accel_deg_s2: float = 900.0
    jerk_deg_s3: float = 9000.0
    smooth: bool = True

    def validate(self) -> None:
        for name, value in (
            ("velocity", self.vel_deg_s),
            ("acceleration", self.accel_deg_s2),
            ("jerk", self.jerk_deg_s3),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ProfileError(f"{name} limit must be a positive number, got {value!r}")


def min_duration(distance_deg: float, limits: MotionLimits) -> float:
    """Shortest duration that keeps a leg of this size inside every limit.

    A duration asked for in a macro is honoured unless it would need the arm driven
    harder than this; that is the safeguard against a step that says "180 degrees in
    0.1 seconds" and gets it.
    """
    distance = abs(float(distance_deg))
    if distance == 0.0 or not limits.smooth:
        return 0.0
    return max(
        PEAK_VEL * distance / limits.vel_deg_s,
        float(np.sqrt(PEAK_ACC * distance / limits.accel_deg_s2)),
        float(np.cbrt(PEAK_JERK * distance / limits.jerk_deg_s3)),
    )


def scaling(n_steps: int, smooth: bool = True) -> np.ndarray:
    """`n_steps` values of s, for the waypoints after the start and up to the end.

    Ends on exactly 1.0 rather than something 1e-16 short of it, because the last
    waypoint is what the arm is left holding.
    """
    if n_steps < 1:
        raise ProfileError(f"a leg needs at least one waypoint, got {n_steps}")
    tau = np.arange(1, n_steps + 1, dtype=float) / n_steps
    s = tau if not smooth else np.polyval(_S, tau)
    s[-1] = 1.0
    return s


def check(
    waypoints: list[np.ndarray],
    q_from: np.ndarray,
    q_to: np.ndarray,
    duration_s: float,
    fps: float,
    limits: MotionLimits,
    joint_bounds: list[tuple[float, float]] | None,
    label: str,
    joint_names: list[str] | None = None,
) -> list[str]:
    """Re-measure a generated leg and refuse it if anything is off.

    Returns advisory notes. Raises ProfileError on anything that must not be sent.
    Called during planning, so a failure here stops the arm from moving at all
    rather than stopping it partway.
    """
    if not waypoints:
        raise ProfileError(f"'{label}' produced no waypoints")
    if len(waypoints) > MAX_PLAN_WAYPOINTS:
        raise ProfileError(f"'{label}' produced {len(waypoints)} waypoints, over the cap")

    q = np.asarray(waypoints, dtype=float)
    q_from = np.asarray(q_from, dtype=float)
    q_to = np.asarray(q_to, dtype=float)

    if not np.isfinite(q).all():
        bad = int(np.argmax(~np.isfinite(q).all(axis=1)))
        raise ProfileError(f"'{label}' waypoint {bad} is not a finite number")

    # Must actually arrive. A profile that lands short leaves the arm somewhere
    # nobody planned for, and every later leg is planned from the wrong place.
    if not np.allclose(q[-1], q_to, atol=1e-6):
        worst = float(np.abs(q[-1] - q_to).max())
        raise ProfileError(f"'{label}' ends {worst:.4f}° from its target")

    # Must not overshoot. This is the oscillation this module exists to prevent, and
    # the one failure that a smooth-looking profile can still hide.
    lo = np.minimum(q_from, q_to) - 1e-6
    hi = np.maximum(q_from, q_to) + 1e-6
    if (q < lo).any() or (q > hi).any():
        j = int(np.argmax((q < lo).any(axis=0) | (q > hi).any(axis=0)))
        over = float(max((lo[j] - q[:, j]).max(), (q[:, j] - hi[j]).max()))
        raise ProfileError(f"'{label}' overshoots joint {j} by {over:.3f}° beyond its endpoints")

    notes: list[str] = []
    if duration_s <= 0.0 or not np.isfinite(duration_s):
        raise ProfileError(f"'{label}' has a non-positive duration ({duration_s})")
    if duration_s > MAX_LEG_SECONDS:
        raise ProfileError(f"'{label}' would take {duration_s:.0f}s, over the {MAX_LEG_SECONDS:.0f}s cap")

    if joint_bounds is not None:
        for j, (low, high) in enumerate(joint_bounds[: q.shape[1]]):
            # The URDF's limits are slightly tighter than what the servos actually
            # allow, so a real parked pose can sit outside them, and a taught pose is
            # by definition somewhere the arm reached. Same rule as contacts that are
            # already present when a macro starts: what is true at either end of the
            # leg is tolerated, and only going further out than both is a fault.
            name = joint_names[j] if joint_names and j < len(joint_names) else f"joint {j}"
            lo_end = min(float(q_from[j]), float(q_to[j]))
            hi_end = max(float(q_from[j]), float(q_to[j]))

            # Slack covers the model being tighter than the servos. Past that an
            # endpoint is not model imprecision, it is a bad number, and tolerating it
            # would let a corrupt pose drive the arm into its own hard stops.
            if lo_end < low - JOINT_LIMIT_SLACK_DEG or hi_end > high + JOINT_LIMIT_SLACK_DEG:
                raise ProfileError(
                    f"'{label}' asks {name} for {lo_end:.1f}..{hi_end:.1f}°, far outside "
                    f"its {low:.1f}..{high:.1f}° limit"
                )

            lo_ok = min(low, lo_end)
            hi_ok = max(high, hi_end)
            col = q[:, j]
            if col.min() < lo_ok - 1e-6 or col.max() > hi_ok + 1e-6:
                raise ProfileError(
                    f"'{label}' drives {name} to {col.min():.1f}..{col.max():.1f}°, "
                    f"beyond both ends of its own move and outside {low:.1f}..{high:.1f}°"
                )
            if lo_ok < low - 1e-6 or hi_ok > high + 1e-6:
                notes.append(
                    f"{name} sits at {lo_ok if lo_ok < low else hi_ok:.1f}°, outside the "
                    f"model's {low:.0f}..{high:.0f}° limit — tolerated, not corrected"
                )

    # Finite differences of what will actually be sent, including the step from the
    # arm's current position into the first waypoint -- the moment a profile that
    # fails to start from rest would show up.
    dt = 1.0 / fps
    series = np.vstack([q_from, q])
    vel = np.diff(series, axis=0) / dt
    for name, data, ceiling, margin in (
        ("velocity", vel, limits.vel_deg_s, VEL_MARGIN),
        ("acceleration", np.diff(vel, axis=0) / dt, limits.accel_deg_s2, ACC_MARGIN),
        ("jerk", np.diff(vel, 2, axis=0) / dt**2, limits.jerk_deg_s3, JERK_MARGIN),
    ):
        if data.size == 0:
            continue
        peak = float(np.abs(data).max())
        if peak > ceiling * margin:
            raise ProfileError(
                f"'{label}' reaches {name} {peak:.0f} against a limit of {ceiling:.0f}"
            )
        if peak > ceiling:
            notes.append(f"'{label}' peaks at {name} {peak:.0f}, just over the {ceiling:.0f} limit")

    return notes
