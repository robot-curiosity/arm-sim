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

"""Tests for SO-101 Studio. No hardware required.

    uv run pytest so101_studio/test_studio.py -v

Deliberately outside tests/ so lerobot's own CI does not pick them up.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import motion  # noqa: E402
import runner  # noqa: E402
from arm import NoArm, grip_stalled  # noqa: E402
from chain import Chain  # noqa: E402
from server import Studio, UserError, handle_command  # noqa: E402
from state import ALL_JOINTS, ARM_JOINTS, Library, Macro, MacroStep, Pose  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
URDF = REPO / "SO101" / "so101_new_calib.urdf"
PAIRS = REPO / "SO101" / "collision_pairs.json"
POSES = REPO / "SO101" / "poses.json"

needs_model = pytest.mark.skipif(
    not URDF.exists(), reason="SO-101 URDF/meshes not present (see SO101/README.md)"
)


# ---------------------------------------------------------------- state


def test_pose_requires_every_joint():
    with pytest.raises(Exception, match="missing joints"):
        Pose("p", {"shoulder_pan": 0.0})


def test_poses_json_round_trips_byte_identically():
    """The CLI scripts share this file. Rewriting it must not reformat it."""
    if not POSES.exists():
        pytest.skip("no poses.json")
    original = POSES.read_text()
    poses = {n: Pose.from_dict(n, b) for n, b in json.loads(original).items()}
    rebuilt = json.dumps({n: p.to_dict() for n, p in sorted(poses.items())}, indent=2, sort_keys=True) + "\n"
    assert rebuilt == original


def test_macro_validation_names_the_step():
    macro = Macro("m", [MacroStep("goto", pose="here"), MacroStep("goto", pose="gone")])
    assert macro.validate({"here"}) == ["step 2: no pose named 'gone'"]


def test_grip_value_bounds():
    assert MacroStep("grip", value=150).validate(set()) is not None
    assert MacroStep("grip", value=50).validate(set()) is None
    assert MacroStep("grip", value="open").validate(set()) is None
    assert MacroStep("grip", value="ajar").validate(set()) is not None


def test_jaw_target_resolves_names():
    assert MacroStep("grip", value="open").jaw_target() == 90.0
    assert MacroStep("grip", value="close").jaw_target() == 0.0
    assert MacroStep("grip", value=33).jaw_target() == 33.0


def test_library_save_is_atomic(tmp_path):
    lib = Library(tmp_path / "p.json", tmp_path / "m.json")
    lib.poses["a"] = Pose(
        "a",
        dict.fromkeys(
            ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"], 0.0
        ),
    )
    lib.save_poses()
    assert not list(tmp_path.glob("*.tmp"))
    reloaded = Library(tmp_path / "p.json", tmp_path / "m.json")
    reloaded.load()
    assert "a" in reloaded.poses


# ---------------------------------------------------------------- arm


def test_grip_stall_detection():
    assert grip_stalled(0.0, 8.0)  # jaws held open by an object
    assert not grip_stalled(0.0, 0.5)  # closed on air
    assert not grip_stalled(90.0, 89.0)


def test_noarm_echoes_commands():
    arm = NoArm(np.zeros(6))
    arm.write(np.arange(6, dtype=float))
    assert np.allclose(arm.read(), np.arange(6))


# ---------------------------------------------------------------- runner


@pytest.fixture(scope="module")
def chain():
    if not URDF.exists():
        pytest.skip("no URDF")
    return Chain(URDF, PAIRS if PAIRS.exists() else None)


@pytest.fixture(scope="module")
def poses():
    lib = Library(POSES, Path("/nonexistent"))
    lib.load()
    if not lib.poses:
        pytest.skip("no taught poses")
    return lib.poses


@needs_model
def test_repeat_expands_the_plan(chain, poses):
    name = next(iter(poses))
    macro = Macro("m", [MacroStep("goto", pose=name, duration=1.0)], repeat=3)
    q0 = np.array(poses[name].as_vector())
    plan = runner.plan(macro, poses, chain, q0, fps=10)
    assert len(plan.legs) == 3
    assert plan.total_waypoints == 30


@needs_model
def test_goto_never_replays_the_recorded_jaw_angle(chain, poses):
    """Replaying a pose's grip would drop whatever the arm is carrying."""
    name = next(n for n, p in poses.items() if p.joints["gripper"] > 50)
    q0 = np.array(poses[name].as_vector())
    q0[5] = 5.0  # jaws currently clamped on something
    plan = runner.plan(Macro("m", [MacroStep("goto", pose=name, duration=0.5)]), poses, chain, q0, fps=10)
    assert all(abs(w[5] - 5.0) < 1e-9 for w in plan.legs[0].waypoints)


@needs_model
def test_preflight_aborts_before_any_motion(chain, poses):
    folded = Pose(
        "folded",
        dict(
            zip(
                ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
                [0, -100, 150, 100, 0, 50],
                strict=True,
            )
        ),
    )
    library = {**poses, "folded": folded}
    first = next(iter(poses))
    macro = Macro(
        "m",
        [
            MacroStep("goto", pose=first, duration=0.5),
            MacroStep("goto", pose="folded", duration=0.5),
        ],
    )
    q0 = np.array(poses[first].as_vector())
    arm = NoArm(q0)
    with pytest.raises(runner.PreflightError):
        runner.plan(macro, library, chain, q0, fps=10)
    assert np.allclose(arm.read(), q0), "planning must not command the arm"


@needs_model
def test_stop_if_empty_distinguishes_held_from_empty(chain, poses):
    class FakeArm(NoArm):
        is_simulated = False

        def __init__(self, q, stall_at=None):
            super().__init__(q)
            self.stall_at = stall_at

        def write(self, q):
            q = np.asarray(q, dtype=float).copy()
            if self.stall_at is not None:
                q[5] = max(q[5], self.stall_at)
            self._q = q

    q0 = np.array(poses[next(iter(poses))].as_vector())
    macro = Macro("m", [MacroStep("grip", value="close", duration=0.1, stop_if_empty=True)])
    plan = runner.plan(macro, poses, chain, q0, fps=10)

    held = [e.kind for e in runner.execute(plan, FakeArm(q0, 8.0), time_scale=100)]
    assert "aborted" not in held and "done" in held

    empty = [e.kind for e in runner.execute(plan, FakeArm(q0, None), time_scale=100)]
    assert "aborted" in empty and "done" not in empty


@needs_model
def test_dry_run_skips_the_grab_check_rather_than_passing_it(chain, poses):
    q0 = np.array(poses[next(iter(poses))].as_vector())
    macro = Macro("m", [MacroStep("grip", value="close", duration=0.1, stop_if_empty=True)])
    plan = runner.plan(macro, poses, chain, q0, fps=10)
    notes = [e.message for e in runner.execute(plan, NoArm(q0), time_scale=100) if e.kind == "note"]
    assert any("needs hardware" in n for n in notes)


@needs_model
def test_stop_flag_halts_mid_run(chain, poses):
    names = list(poses)
    macro = Macro("m", [MacroStep("goto", pose=n, duration=1.0) for n in names], repeat=5)
    q0 = np.array(poses[names[0]].as_vector())
    plan = runner.plan(macro, poses, chain, q0, fps=30)
    stop = threading.Event()
    kinds = []
    for i, event in enumerate(runner.execute(plan, NoArm(q0), stop, time_scale=100)):
        kinds.append(event.kind)
        if i == 20:
            stop.set()
    assert kinds[-1] == "aborted"
    assert len(kinds) < plan.total_waypoints


# ---------------------------------------------------------------- studio


@pytest.fixture
def studio(chain, tmp_path):
    lib = Library(POSES, tmp_path / "macros.json")
    lib.load()
    return Studio(lib, chain, viewer=None, table_z=None, table_margin=0.02, fps=30.0)


@needs_model
def test_live_run_refused_without_an_arm(studio):
    handle_command(
        studio,
        {
            "cmd": "save_macro",
            "name": "m",
            "repeat": 1,
            "steps": [{"kind": "wait", "seconds": 0.1}],
        },
    )
    with pytest.raises(UserError, match="needs a connected arm"):
        handle_command(studio, {"cmd": "run", "macro": "m", "live": True})


@needs_model
def test_deleting_a_pose_used_by_a_macro_is_refused(studio):
    name = next(iter(studio.library.poses))
    handle_command(
        studio,
        {
            "cmd": "save_macro",
            "name": "m",
            "repeat": 1,
            "steps": [{"kind": "goto", "pose": name, "duration": 1.0}],
        },
    )
    with pytest.raises(UserError, match="is used by macro"):
        handle_command(studio, {"cmd": "delete_pose", "name": name})
    assert name in studio.library.poses


def test_hidden_elements_stay_hidden():
    """Regression: `#livebanner {display:flex}` beat the UA's `[hidden]{display:none}`,
    so the LIVE RUN warning showed permanently. A banner that is always on teaches
    you to ignore it, which is worse than having none."""
    css = (Path(__file__).parent / "static" / "style.css").read_text()
    assert "[hidden] { display: none !important; }" in css

    # Anything that sets `display` needs that override to be hideable at all.
    html = (Path(__file__).parent / "static" / "index.html").read_text()
    for element_id in ("livebanner", "no3d", "stopbtn", "progresswrap", "toast"):
        assert f'id="{element_id}"' in html


class StallingArm(NoArm):
    """An arm whose jaws cannot get past `blocked_at`, as if gripping an object."""

    is_simulated = False

    def __init__(self, q, blocked_at: float):
        super().__init__(q)
        self.blocked_at = blocked_at
        self.jaw_commands: list[float] = []

    def write(self, q):
        q = np.asarray(q, dtype=float).copy()
        self.jaw_commands.append(float(q[runner.JAW]))
        q[runner.JAW] = max(float(q[runner.JAW]), self.blocked_at)
        super().write(q)


@needs_model
def test_a_stalled_grip_stops_straining_against_the_object(studio):
    """Regression, from a real overload: planning bakes the *commanded* jaw angle
    into every later waypoint. Once the jaws stall that angle is unreachable, so the
    servo pulled at full current for the rest of the run and stayed there after it
    finished — until the motor latched its overload fault and left the bus."""
    poses = studio.library.poses
    names = list(poses)
    macro = Macro(
        "grab_and_go",
        [
            MacroStep("grip", value="close", duration=0.2),
            MacroStep("goto", pose=names[0], duration=0.2),
        ],
    )
    blocked_at = 8.5
    q0 = np.array(poses[names[0]].as_vector(), dtype=float)
    arm = StallingArm(q0, blocked_at)
    p = runner.plan(macro, poses, studio.chain, q0, fps=10.0)

    notes = [e.message for e in runner.execute(p, arm) if e.kind == "note"]
    assert any("holding at" in n for n in notes), notes

    # Everything commanded after the stall must respect where the jaws really are.
    after_stall = arm.jaw_commands[arm.jaw_commands.index(0.0) + 1 :]
    assert after_stall, "no jaw commands issued after the grip"
    for angle in after_stall:
        assert angle > blocked_at - 3.0, f"still straining: commanded {angle}° against {blocked_at}°"

    # And the last thing the servo is left holding is not the impossible angle.
    assert arm.jaw_commands[-1] > blocked_at - 3.0


@needs_model
def test_the_grab_guard_never_aborts_on_an_opening_grip(studio):
    """Regression: the guard fired whenever a grip reached its angle, including an
    open. Reaching the open angle is the success case, so a macro that did exactly
    what it was told aborted with 'jaws closed ... nothing there' while the jaws
    were plainly open."""
    poses = studio.library.poses
    q0 = np.array(poses[next(iter(poses))].as_vector(), dtype=float)
    q0[runner.JAW] = 0.0  # start closed, so "open" really does open
    macro = Macro("handshake", [MacroStep("grip", value="open", duration=0.2, stop_if_empty=True)])

    arm = StallingArm(q0, blocked_at=0.0)  # jaws free to open all the way
    arm.is_simulated = False
    events = list(runner.execute(runner.plan(macro, poses, studio.chain, q0, fps=10.0), arm))

    assert not [e for e in events if e.kind == "aborted"], [e.message for e in events]
    assert any("opens the jaws" in e.message for e in events if e.kind == "note")
    assert events[-1].kind == "done"


@needs_model
def test_a_stalled_open_still_eases_off(studio):
    """Jaws that cannot quite reach their open angle strain exactly as hard as jaws
    holding an object, so the ease-off must not be limited to closing."""
    poses = studio.library.poses
    q0 = np.array(poses[next(iter(poses))].as_vector(), dtype=float)
    q0[runner.JAW] = 0.0
    macro = Macro("open_hard", [MacroStep("grip", value="open", duration=0.2, stop_if_empty=True)])

    class Limited(StallingArm):
        def write(self, q):  # jaws jam at 83.3 degrees, as the real arm does
            q = np.asarray(q, dtype=float).copy()
            self.jaw_commands.append(float(q[runner.JAW]))
            q[runner.JAW] = min(float(q[runner.JAW]), 83.3)
            NoArm.write(self, q)

    arm = Limited(q0, blocked_at=0.0)
    arm.is_simulated = False
    events = list(runner.execute(runner.plan(macro, poses, studio.chain, q0, fps=10.0), arm))

    assert any("holding at" in e.message for e in events if e.kind == "note")
    assert arm.jaw_commands[-1] == pytest.approx(85.3), arm.jaw_commands[-1]
    assert not [e for e in events if e.kind == "aborted"]


@needs_model
def test_a_later_grip_is_not_pinned_by_an_earlier_stall(studio):
    """Regression: the eased hold angle was applied to every waypoint that followed,
    including the next grip's. One stall then pinned the jaws for the whole macro and
    every later open or close silently did nothing."""
    poses = studio.library.poses
    q0 = np.array(poses[next(iter(poses))].as_vector(), dtype=float)
    q0[runner.JAW] = 90.0
    macro = Macro(
        "grab_then_release",
        [
            MacroStep("grip", value="close", duration=0.2),  # stalls on the object
            MacroStep("grip", value="open", duration=0.2),  # must still be obeyed
        ],
    )
    arm = StallingArm(q0, blocked_at=20.0)  # jaws cannot close past 20 degrees
    list(runner.execute(runner.plan(macro, poses, studio.chain, q0, fps=10.0), arm))

    assert max(arm.jaw_commands) > 80.0, (
        f"the open was never commanded; jaw only ever asked for {sorted(set(arm.jaw_commands))}"
    )


def test_arm_torque_cannot_be_starved_below_holding_its_own_weight():
    """The arm joints hold the arm up. A ceiling low enough to be interesting for the
    gripper would let the arm sag or fold, so there is a floor no setting may pass."""
    from arm import MIN_ARM_TORQUE_PCT, ForceError, ForceSettings

    with pytest.raises(ForceError, match="cannot hold itself up"):
        ForceSettings(arm_torque_pct=MIN_ARM_TORQUE_PCT - 1).validate()
    ForceSettings(arm_torque_pct=MIN_ARM_TORQUE_PCT).validate()

    # The gripper carries only what it holds, so it is allowed much lower.
    ForceSettings(grip_torque_pct=10.0).validate()
    with pytest.raises(ForceError, match="grip torque"):
        ForceSettings(grip_torque_pct=0.0).validate()


def test_guard_and_firmness_are_range_checked():
    from arm import ForceError, ForceSettings

    for bad, match in (
        ({"guard_deg": 0.0}, "guard"),
        ({"guard_deg": 90.0}, "guard"),
        ({"hold_deg": -1.0}, "firmness"),
        ({"hold_deg": 40.0}, "firmness"),
    ):
        with pytest.raises(ForceError, match=match):
            ForceSettings(**bad).validate()


def test_a_looser_guard_stops_calling_servo_lag_an_object():
    """The whole point of the knob: at what gap do the jaws count as holding."""
    from arm import grip_hold_angle, grip_stalled

    assert grip_stalled(0.0, 3.0, guard_deg=2.0) is True
    assert grip_stalled(0.0, 3.0, guard_deg=5.0) is False

    # Firmness sets how far past the stall it keeps pulling.
    assert grip_hold_angle(0.0, 20.0, hold_deg=1.0) == pytest.approx(19.0)
    assert grip_hold_angle(0.0, 20.0, hold_deg=8.0) == pytest.approx(12.0)


def test_torque_ceilings_are_written_to_every_servo_as_raw_units():
    """Torque_Limit counts raw 0.1% units, not joint angles, so it must bypass the
    bus's normalisation. It is also RAM: the EEPROM twin is deliberately untouched,
    because a mistake there survives the reboot that would otherwise undo it."""
    from arm import TORQUE_LIMIT_REGISTER, ForceSettings, RealArm

    writes: list[tuple] = []

    class FakeBus:
        def write(self, data_name, motor, value, *, normalize=True, num_retry=0):
            writes.append((data_name, motor, value, normalize))

    link = object.__new__(RealArm)
    link.robot = type("R", (), {"bus": FakeBus()})()
    link.apply_force(ForceSettings(grip_torque_pct=30.0, arm_torque_pct=80.0))

    assert {w[1] for w in writes} == set(ALL_JOINTS), "every servo must get a ceiling"
    assert all(w[0] == TORQUE_LIMIT_REGISTER and w[3] is False for w in writes)
    assert dict((w[1], w[2]) for w in writes)["gripper"] == 300
    assert dict((w[1], w[2]) for w in writes)["shoulder_pan"] == 800
    assert not any("Max_Torque" in w[0] for w in writes), "must not write the EEPROM limit"


def test_engaging_torque_adopts_the_current_pose_first():
    """A Feetech servo waking up drives to its stored goal, not to where it is. After
    the arm has been moved by hand with torque off -- the whole reason for releasing
    it -- that goal is stale, so enabling torque alone snaps the arm back to whatever
    was last commanded. Observed for real: a parked arm would have jumped to the end
    pose of a macro that ran twenty minutes earlier."""
    from arm import RealArm

    order: list[str] = []
    here = {f"{j}.pos": 12.0 for j in ALL_JOINTS}

    class FakeBus:
        def enable_torque(self):
            order.append("enable_torque")

    class FakeRobot:
        bus = FakeBus()

        def get_observation(self):
            order.append("read")
            return here

        def send_action(self, action):
            order.append("write")
            assert action == here, "must adopt exactly where the arm is now"

    link = object.__new__(RealArm)
    link.robot = FakeRobot()
    link.torque = False
    link.hold_torque()

    assert order == ["read", "write", "enable_torque"], order
    assert link.torque is True


def test_grip_hold_angle_never_asks_for_more_than_was_asked_for():
    from arm import grip_hold_angle

    # Closing: ease back off the object, but never past the original request.
    assert grip_hold_angle(target_deg=0.0, reached_deg=8.5) == pytest.approx(6.5)
    assert grip_hold_angle(target_deg=0.0, reached_deg=1.0) == pytest.approx(0.0)
    # Opening against a mechanical limit is the same problem mirrored.
    assert grip_hold_angle(target_deg=90.0, reached_deg=83.3) == pytest.approx(85.3)
    assert grip_hold_angle(target_deg=90.0, reached_deg=89.5) == pytest.approx(90.0)


# ---------------------------------------------------------------- motion profile


def _traj(plan) -> np.ndarray:
    """One continuous trajectory. Leg boundaries are where linear interpolation
    hides its jerk, so measuring per-leg would flatter it."""
    rows = [plan.q_start]
    for leg in plan.legs:
        rows.extend(leg.waypoints)
    return np.array(rows)


def test_the_profile_starts_and_ends_at_rest():
    """A velocity step at the ends is what makes a servo overshoot and ring."""
    s = motion.scaling(120)
    v = np.diff(s)
    assert v[0] < v.max() / 50, f"leg starts at {v[0] / v.max():.1%} of peak speed"
    assert v[-1] < v.max() / 50, f"leg ends at {v[-1] / v.max():.1%} of peak speed"
    assert np.all(v >= -1e-12), "profile reverses — that is the oscillation itself"
    assert s[-1] == 1.0, "must land exactly on the target, not near it"


def test_a_duration_that_would_break_a_limit_is_stretched():
    limits = motion.MotionLimits(vel_deg_s=90.0, accel_deg_s2=300.0, jerk_deg_s3=2000.0)
    assert motion.min_duration(180.0, limits) > 4.0
    assert motion.min_duration(0.0, limits) == 0.0


@needs_model
def test_profiling_cuts_jerk_against_plain_interpolation(studio):
    poses = studio.library.poses
    names = list(poses)
    macro = Macro("sweep", [MacroStep("goto", pose=n, duration=1.0) for n in names[:3]])
    q0 = np.array(poses[names[0]].as_vector(), dtype=float)

    def peak_jerk(smooth):
        p = runner.plan(
            macro, poses, studio.chain, q0, fps=30.0,
            limits=motion.MotionLimits(smooth=smooth),
        )
        return float(np.abs(np.diff(np.diff(_traj(p), axis=0) * 30.0, 2, axis=0) * 900.0).max())

    assert peak_jerk(True) < peak_jerk(False) / 5.0


# ---------------------------------------------------------------- input shaping


def _ring(command: np.ndarray, fps: float, freq_hz: float, damping: float = 0.08) -> float:
    """Drive a damped second-order mode with a command and return the peak wobble
    remaining after the command has stopped moving. This is the arm flexing on its
    payload, which is the thing a shaper exists to cancel."""
    omega = 2 * np.pi * freq_hz
    dt = 1.0 / fps
    held = np.concatenate([command, np.repeat(command[-1], int(3 * fps))])
    x, v, out, sub = held[0], 0.0, [], 20
    for target in held:
        for _ in range(sub):
            v += (omega**2 * (target - x) - 2 * damping * omega * v) * dt / sub
            x += v * dt / sub
        out.append(x)
    return float(np.abs(np.array(out[len(command) :]) - held[-1]).max())


def _shaped_command(shaper: motion.ShaperSettings, fps: float = 30.0) -> np.ndarray:
    s = motion.scaling(int(1.0 * fps))
    if shaper.enabled:
        s = motion.shape_scaling(s, *motion.shaper_impulses(shaper), fps)
    return np.concatenate([[0.0], s]) * 30.0  # a 30 degree move


def test_shaper_impulses_sum_to_one_and_never_reverse():
    """Amplitudes summing to 1 is what keeps a shaped move landing where the
    unshaped one would; a negative impulse would drive the joint backwards."""
    for kind in motion.SHAPER_KINDS:
        times, amps = motion.shaper_impulses(motion.ShaperSettings(kind=kind, freq_hz=3.0))
        assert amps.sum() == pytest.approx(1.0)
        assert (amps > 0).all()
        assert times[0] == 0.0 and np.all(np.diff(times) > 0)


def test_shaping_cancels_the_ringing_it_is_tuned_for():
    unshaped = _ring(_shaped_command(motion.ShaperSettings(enabled=False)), 30.0, 3.0)
    for kind in ("zv", "zvd"):
        shaped = _ring(_shaped_command(motion.ShaperSettings(True, kind, 3.0, 0.08)), 30.0, 3.0)
        assert shaped < unshaped / 20, f"{kind}: {shaped:.4f} vs {unshaped:.4f}"


def test_robust_shapers_keep_working_when_a_payload_shifts_the_frequency():
    """The reason to prefer ZVD or EI. A payload lowers the arm's natural frequency,
    so a shaper tuned on the empty arm is detuned exactly when something heavy is in
    the jaws — which is when the ringing was complained about."""
    loaded = 2.0  # tuned for 3 Hz, really ringing at 2
    unshaped = _ring(_shaped_command(motion.ShaperSettings(enabled=False)), 30.0, loaded)
    result = {
        kind: _ring(_shaped_command(motion.ShaperSettings(True, kind, 3.0, 0.08)), 30.0, loaded)
        for kind in motion.SHAPER_KINDS
    }
    assert result["zvd"] < result["zv"], result
    assert result["ei"] < result["zv"], result
    assert result["ei"] < unshaped / 4, result


def test_a_shaped_move_still_lands_exactly_on_target():
    """Shaping stretches a leg. If the tail did not settle on 1.0 every macro would
    creep, and every later leg would be planned from the wrong place."""
    for kind in motion.SHAPER_KINDS:
        s = motion.scaling(45)
        shaped = motion.shape_scaling(s, *motion.shaper_impulses(
            motion.ShaperSettings(kind=kind, freq_hz=3.0)), 30.0)
        assert shaped[-1] == 1.0
        assert len(shaped) > len(s), "a shaper must lengthen the move"
        assert np.all(np.diff(shaped) >= -1e-12), "shaped move reverses"
        assert shaped.min() >= 0.0 and shaped.max() <= 1.0 + 1e-12


@needs_model
def test_a_shaped_plan_passes_every_existing_safeguard(studio):
    """Shaping must compose with the checks rather than need exemptions from them."""
    poses = studio.library.poses
    names = list(poses)
    macro = Macro("m", [MacroStep("goto", pose=n, duration=1.0) for n in names[:3]])
    q0 = np.array(poses[names[0]].as_vector(), dtype=float)

    plain = runner.plan(macro, poses, studio.chain, q0, fps=30.0)
    shaped = runner.plan(
        macro, poses, studio.chain, q0, fps=30.0,
        shaper=motion.ShaperSettings(True, "zvd", 3.0, 0.08),
    )
    assert shaped.duration_s > plain.duration_s
    for leg_plain, leg_shaped in zip(plain.legs, shaped.legs, strict=True):
        if leg_plain.waypoints:
            assert np.allclose(leg_shaped.waypoints[-1], leg_plain.waypoints[-1], atol=1e-6)


def test_a_nonsense_shaper_is_refused():
    for bad, match in (
        ({"kind": "magic"}, "shaper must be one of"),
        ({"freq_hz": 0.0}, "frequency"),
        ({"freq_hz": 500.0}, "frequency"),
        ({"damping": 1.0}, "damping"),
        ({"damping": -0.1}, "damping"),
    ):
        with pytest.raises(motion.ProfileError, match=match):
            motion.ShaperSettings(enabled=True, **bad).validate()


# ---------------------------------------------------------------- safeguards


def test_no_module_here_shadows_the_standard_library():
    """Running the package puts this directory ahead of the stdlib on sys.path, so a
    module named after one shadows it for every library in the process too. A file
    called profile.py did exactly that: meshcat's import chain got it instead of the
    stdlib profiler and the 3D view died with "module 'profile' has no attribute
    'run'" — a failure with nothing in it to suggest the cause."""
    import sysconfig

    stdlib = {p.stem for p in Path(sysconfig.get_paths()["stdlib"]).glob("*.py")}
    ours = {p.stem for p in Path(__file__).parent.glob("*.py")}
    assert not (ours & stdlib), f"shadows the standard library: {sorted(ours & stdlib)}"


def test_bad_limits_are_refused_rather_than_used():
    for bad in ({"vel_deg_s": 0.0}, {"accel_deg_s2": -1.0}, {"jerk_deg_s3": float("nan")}):
        with pytest.raises(motion.ProfileError):
            motion.MotionLimits(**bad).validate()


@pytest.mark.parametrize(
    "corrupt,expected",
    [
        (lambda w: w.__setitem__(2, w[2] * np.nan), "finite"),
        (lambda w: w.__setitem__(-1, w[-1] + 5.0), "ends"),
        (lambda w: w.__setitem__(3, w[3] + 40.0), "overshoot"),
    ],
)
def test_a_rogue_trajectory_is_caught_before_it_is_sent(corrupt, expected):
    """The whole point of re-measuring: the profile maths is not trusted on its own.
    Whatever goes wrong upstream, these waypoints must not reach the arm."""
    q_from = np.zeros(6)
    q_to = np.full(6, 30.0)
    waypoints = [q_from + s * (q_to - q_from) for s in motion.scaling(30)]
    corrupt(waypoints)

    with pytest.raises(motion.ProfileError, match=expected):
        motion.check(waypoints, q_from, q_to, 1.0, 30.0, motion.MotionLimits(), None, "leg")


def test_a_pose_far_outside_the_joint_limits_is_refused():
    q_from = np.zeros(6)
    q_to = np.full(6, 200.0)  # not model slack, a bad number
    waypoints = [q_from + s * (q_to - q_from) for s in motion.scaling(600)]
    bounds = [(-110.0, 110.0)] * 6

    with pytest.raises(motion.ProfileError, match="far outside"):
        motion.check(waypoints, q_from, q_to, 20.0, 30.0, motion.MotionLimits(), bounds, "leg")


def test_a_pose_just_outside_the_joint_limits_is_tolerated():
    """The real arm parks at shoulder_lift -104.8° against a -100° model limit. That
    is the model being tighter than the servos, and blocking on it stops every macro
    from a parked start — the same reason contacts present at the start are tolerated."""
    q_from = np.full(6, -104.8)
    q_to = np.full(6, -104.8)  # a grip: the arm joints do not move at all
    waypoints = [q_from + s * (q_to - q_from) for s in motion.scaling(30)]
    bounds = [(-100.0, 100.0)] * 6

    notes = motion.check(
        waypoints, q_from, q_to, 1.0, 30.0, motion.MotionLimits(), bounds, "grip close",
        ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
    )
    assert any("shoulder_lift" in n and "tolerated" in n for n in notes), notes


@needs_model
def test_a_rogue_profile_aborts_the_plan_and_moves_nothing(studio, monkeypatch):
    """A profile that overshoots must stop the macro at planning time, keeping the
    same move-nothing guarantee as a collision."""
    poses = studio.library.poses
    names = list(poses)
    macro = Macro("m", [MacroStep("goto", pose=names[1], duration=1.0)])
    q0 = np.array(poses[names[0]].as_vector(), dtype=float)

    real_scaling = motion.scaling

    def overshooting(n_steps, smooth=True):
        s = real_scaling(n_steps, smooth)
        s[n_steps // 2] = 1.6  # a 60% overshoot partway through
        return s

    monkeypatch.setattr(runner.motion, "scaling", overshooting)

    # Collision checking catches this one too, and fires first. Turning it off leaves
    # the profile check as the only thing standing between the fault and the arm,
    # which is exactly what needs proving.
    with pytest.raises(runner.PreflightError, match="overshoot"):
        runner.plan(macro, poses, studio.chain, q0, fps=30.0, check_self_collision=False)

    with pytest.raises(runner.PreflightError):
        runner.plan(macro, poses, studio.chain, q0, fps=30.0)


def test_the_waypoint_cap_stops_a_runaway_plan():
    q_from = np.zeros(6)
    q_to = np.full(6, 1.0)
    too_many = [q_from] * (motion.MAX_PLAN_WAYPOINTS + 1)
    with pytest.raises(motion.ProfileError, match="over the cap"):
        motion.check(too_many, q_from, q_to, 1.0, 30.0, motion.MotionLimits(), None, "leg")


def _app_js() -> str:
    return (Path(__file__).parent / "static" / "app.js").read_text()


def test_every_rebuilt_list_is_guarded():
    """Regression: the poll rebuilt each list every 120 ms, whether or not anything
    had changed. That closed open dropdowns and swallowed button presses, because a
    click needs mousedown and mouseup to land on the same node. Any renderer that
    clears a container must first check that its contents actually changed."""
    source = _app_js()
    for name in ("renderPoses", "renderMacroSelect", "renderSteps", "renderLog"):
        start = source.index(f"function {name}(")
        body = source[start : source.index("\n}", start)]
        assert 'innerHTML = ""' in body or "innerHTML = entries" in body, (
            f"{name} no longer rebuilds — drop it from this test"
        )
        assert "unchanged(" in body, f"{name} rebuilds unconditionally on every poll"


def test_edits_redraw_the_step_list_immediately():
    """The guards skip a redraw while focus is inside the list, which is exactly
    where focus is when a step is reordered or removed. Those handlers must force."""
    source = _app_js()
    # render() is the poll path and must stay guarded; everything else is an edit.
    start = source.index("function render(")
    edits = source[:start] + source[source.index("\n}", start) :]
    assert "renderSteps();" not in edits, "an edit path still calls renderSteps() unforced"
    assert "renderSteps(true)" in edits


def test_controls_the_server_cannot_honour_are_not_offered():
    """A long-running server can be older than the page it just served, since the
    static files reload on refresh and the Python does not. Clicking a control that
    the server has never heard of reads as a bug in the page."""
    html = (Path(__file__).parent / "static" / "index.html").read_text()
    assert 'id="motionpanel" hidden' in html, "the Motion panel must start hidden"

    source = _app_js()
    assert '$("motionpanel").hidden = !m' in source
    assert "unknown command" in source, "an out-of-date server should say so"


def test_slider_release_is_tracked_on_the_document():
    """Listening for the release on the slider itself misses one that lands off the
    track, which froze every slider against server updates for the rest of the run."""
    source = _app_js()
    assert 'document.addEventListener("pointerup"' in source
    assert "range.onmouseup" not in source


@needs_model
def test_watchdog_halts_a_live_run_when_the_browser_goes_quiet(studio):
    """A closed tab must not leave a macro running against unwatched hardware."""
    studio.arm = NoArm(studio.q)
    studio.arm.is_simulated = False  # pretend it is real so the run counts as live
    studio.connected = True

    names = list(studio.library.poses)
    handle_command(
        studio,
        {
            "cmd": "save_macro",
            "name": "long",
            "repeat": 3,
            "steps": [{"kind": "goto", "pose": n, "duration": 3.0} for n in names],
        },
    )
    handle_command(studio, {"cmd": "run", "macro": "long", "live": True})
    assert studio.run_state["active"]

    # Browser stops polling: last_poll stops advancing.
    studio.last_poll = time.monotonic() - 5.0

    deadline = time.time() + 8.0
    while time.time() < deadline:
        studio.tick()
        if not studio.run_state["active"]:
            break
        time.sleep(0.05)

    assert not studio.run_state["active"], "watchdog failed to halt the live run"
    assert any("silent" in e["message"] for e in studio.log)


# ---------------------------------------------------------------- effort


class FakeEffortBus:
    """A servo bus that answers the read-only effort registers."""

    def __init__(
        self, load=None, overload=None, current=None, fail=(),
        temperature=None, status=None, granted=None, ceiling=None,
    ):
        self.load = load or dict.fromkeys(ALL_JOINTS, 0)
        self.overload = overload
        self.current = current
        self.temperature = temperature
        self.status = status
        self.granted = granted
        self.ceiling = ceiling
        self.fail = set(fail)
        self.reads: list[tuple[str, bool]] = []
        self.writes: list[tuple] = []

    def write(self, data_name, motor, value, *, normalize=True, num_retry=0):
        self.writes.append((data_name, motor, value, normalize))

    def sync_read(self, data_name, motors=None, *, normalize=True, num_retry=0):
        self.reads.append((data_name, normalize))
        if data_name in self.fail:
            raise RuntimeError(f"no status packet for {data_name}")
        if data_name == "Present_Load":
            return dict(self.load)
        if data_name == "Overload_Torque":
            return dict(self.overload if self.overload is not None else {})
        if data_name == "Present_Current":
            return dict(self.current if self.current is not None else {})
        if data_name == "Present_Temperature":
            return dict(self.temperature or {})
        if data_name == "Status":
            return dict(self.status or {})
        if data_name == "Torque_Limit":
            return dict(self.granted or {})
        if data_name == "Max_Torque_Limit":
            return dict(self.ceiling or {})
        raise AssertionError(f"unexpected register {data_name}")


def _real_arm_with(bus):
    from arm import RealArm

    link = object.__new__(RealArm)
    link.robot = type("R", (), {"bus": bus})()
    link._overload_pct = link._read_overload_thresholds()
    return link


def test_load_is_read_as_signed_percent_against_the_servos_own_trip_point():
    """Present_Load counts 0.1% units of full torque, so 600 is 60%. What makes it
    worth reading rather than guessing at is that the same number is what the servo's
    overload protection compares against Overload_Torque -- so scaling by that gives
    a real distance to the fault, not an invented one."""
    bus = FakeEffortBus(
        load={j: 120 for j in ALL_JOINTS} | {"gripper": 600},
        overload=dict.fromkeys(ALL_JOINTS, 80),
    )
    effort = _real_arm_with(bus).read_effort()

    assert effort["gripper"].load_pct == pytest.approx(60.0)
    assert effort["gripper"].strain == pytest.approx(0.75)
    assert effort["shoulder_pan"].load_pct == pytest.approx(12.0)

    # None of these registers is a joint angle. Putting them through the position
    # calibration would silently turn percentages into degrees.
    assert all(normalize is False for _, normalize in bus.reads)


def test_a_servo_pushing_the_other_way_still_reads_as_strain():
    """Bit 10 of Present_Load is direction, not magnitude. Treating a joint holding a
    load one way as unstrained would miss exactly the case worth watching."""
    bus = FakeEffortBus(
        load={j: 0 for j in ALL_JOINTS} | {"elbow_flex": -700},
        overload=dict.fromkeys(ALL_JOINTS, 80),
    )
    effort = _real_arm_with(bus).read_effort()

    assert effort["elbow_flex"].load_pct == pytest.approx(-70.0)
    assert effort["elbow_flex"].straining is True


def test_a_servo_that_will_not_report_its_trip_point_is_not_read_as_already_overloaded():
    """A missing Overload_Torque read must not leave a threshold of zero, which would
    divide every reading into permanent alarm."""
    from arm import FALLBACK_OVERLOAD_PCT

    for bus in (
        FakeEffortBus(load=dict.fromkeys(ALL_JOINTS, 100), fail={"Overload_Torque"}),
        FakeEffortBus(
            load=dict.fromkeys(ALL_JOINTS, 100), overload=dict.fromkeys(ALL_JOINTS, 0)
        ),
    ):
        effort = _real_arm_with(bus).read_effort()
        assert effort["gripper"].overload_pct == FALLBACK_OVERLOAD_PCT
        assert effort["gripper"].straining is False, "10% must not read as an alarm"


def test_a_firmware_without_current_sensing_says_so_instead_of_reporting_zero():
    """Some STS3215 firmware never populates Present_Current. Showing '0 mA' beside a
    visibly straining arm would be a lie about a measurement rather than an admission
    of a missing one -- and it must not cost the load reading that does work."""
    quiet = FakeEffortBus(
        load=dict.fromkeys(ALL_JOINTS, 500),
        overload=dict.fromkeys(ALL_JOINTS, 80),
        current=dict.fromkeys(ALL_JOINTS, 0),
    )
    broken = FakeEffortBus(
        load=dict.fromkeys(ALL_JOINTS, 500),
        overload=dict.fromkeys(ALL_JOINTS, 80),
        fail={"Present_Current"},
    )
    for bus in (quiet, broken):
        effort = _real_arm_with(bus).read_effort()
        assert effort["gripper"].current_ma is None
        assert effort["gripper"].load_pct == pytest.approx(50.0), "load must survive"

    live = FakeEffortBus(
        load=dict.fromkeys(ALL_JOINTS, 500),
        overload=dict.fromkeys(ALL_JOINTS, 80),
        current=dict.fromkeys(ALL_JOINTS, 100),
    )
    assert _real_arm_with(live).read_effort()["gripper"].current_ma == pytest.approx(650.0)


def test_a_simulated_arm_reports_no_effort_rather_than_a_convincing_zero():
    """There is no weight, friction or payload to strain against. A row of zeroes
    would make a dry run look like it had measured a grip it never made."""
    assert NoArm().read_effort() == {}


@needs_model
def test_effort_is_not_sampled_during_a_live_run(studio):
    """The run loop writes waypoints on a clock over the same serial bus. Stealing
    time from it would show up as motion jitter, which is the thing the whole motion
    profile exists to prevent."""
    calls = []

    class Busy:
        torque = True

        def read_effort(self):
            calls.append(1)
            return {}

    studio.arm = Busy()
    studio.connected = True

    studio.run_state["active"] = True
    studio._sample_effort()
    assert calls == [], "must not touch the bus mid-run"

    studio.run_state["active"] = False
    studio._sample_effort()
    assert calls == [1]


@needs_model
def test_a_joint_crossing_its_trip_point_warns_once_not_every_sample(studio):
    """At two samples a second, a warning per sample would bury the log it is trying
    to be seen in."""
    from arm import Effort

    reading = {"gripper": Effort(load_pct=75.0, overload_pct=80.0)}

    class Straining:
        torque = True

        def read_effort(self):
            return reading

    studio.arm = Straining()
    studio.connected = True

    for _ in range(5):
        studio._effort_at = 0.0
        studio._sample_effort()

    warnings = [e for e in studio.log if e["level"] == "warn" and "gripper" in e["message"]]
    assert len(warnings) == 1, f"warned {len(warnings)} times"
    assert "drops the motor off the bus" in warnings[0]["message"]

    # Easing off and straining again is news again.
    reading["gripper"] = Effort(load_pct=5.0, overload_pct=80.0)
    studio._effort_at = 0.0
    studio._sample_effort()
    reading["gripper"] = Effort(load_pct=75.0, overload_pct=80.0)
    studio._effort_at = 0.0
    studio._sample_effort()
    assert len([e for e in studio.log if e["level"] == "warn" and "gripper" in e["message"]]) == 2


@needs_model
def test_a_flaky_bus_read_clears_the_reading_instead_of_freezing_it(studio):
    """A stale load number on screen is worse than no number: it reads as live."""

    class Flaky:
        torque = True
        ok = True

        def read_effort(self):
            if not self.ok:
                raise RuntimeError("There is no status packet!")
            from arm import Effort

            return {"gripper": Effort(load_pct=10.0, overload_pct=80.0)}

    arm = Flaky()
    studio.arm = arm
    studio.connected = True
    studio._effort_at = 0.0
    studio._sample_effort()
    assert studio.snapshot()["effort"]["joints"]["gripper"]["load"] == 10.0

    arm.ok = False
    studio._effort_at = 0.0
    studio._sample_effort()
    snap = studio.snapshot()["effort"]
    assert snap["joints"] == {}
    assert "no status packet" in snap["error"]


def test_the_fault_byte_is_decoded_with_the_sdks_own_bits():
    """These are the bits scservo_sdk's getRxPacketError uses -- the same decode that
    produced '[RxPacketError] Overload error!' in the log. Reading Status gets the
    same answer without having to wait for a transaction to fail against a motor that
    has already left the bus."""
    from arm import fault_names

    assert fault_names(0) == ()
    assert fault_names(32) == ("overload",)
    assert fault_names(4) == ("overheating",)
    assert fault_names(1 | 8) == ("input voltage", "over-current")
    # Bit 16 is not one of the SDK's five and must not be invented into a fault.
    assert fault_names(16) == ()


def test_a_faulting_servo_is_reported_by_name_alongside_its_heat():
    bus = FakeEffortBus(
        load=dict.fromkeys(ALL_JOINTS, 200),
        overload=dict.fromkeys(ALL_JOINTS, 80),
        temperature=dict.fromkeys(ALL_JOINTS, 41) | {"gripper": 68},
        status=dict.fromkeys(ALL_JOINTS, 0) | {"gripper": 32},
    )
    effort = _real_arm_with(bus).read_effort()

    assert effort["gripper"].faults == ("overload",)
    assert effort["gripper"].temperature_c == 68.0
    assert effort["shoulder_pan"].faults == ()


def test_missing_heat_or_status_does_not_cost_the_load_reading():
    """Same rule as current: the optional extras are a bonus, never a dependency."""
    bus = FakeEffortBus(
        load=dict.fromkeys(ALL_JOINTS, 300),
        overload=dict.fromkeys(ALL_JOINTS, 80),
        fail={"Present_Temperature", "Status", "Present_Current"},
    )
    effort = _real_arm_with(bus).read_effort()

    assert effort["gripper"].load_pct == pytest.approx(30.0)
    assert effort["gripper"].temperature_c is None
    assert effort["gripper"].faults == ()


def test_the_torque_ceiling_reported_is_the_one_the_servo_granted():
    """lerobot's own SO101Follower.configure() writes the gripper's EEPROM
    Max_Torque_Limit down to 500 on every connect, so asking for 100% cannot be
    honoured. Reading it back rather than echoing the request is what stops the panel
    from overstating the force the arm can apply."""
    from arm import ForceSettings, RealArm

    bus = FakeEffortBus(
        # What the servos accepted into Torque_Limit...
        granted=dict.fromkeys(ALL_JOINTS, 1000),
        # ...under an EEPROM ceiling that is lower for the gripper.
        ceiling=dict.fromkeys(ALL_JOINTS, 1000) | {"gripper": 500},
    )
    link = object.__new__(RealArm)
    link.robot = type("R", (), {"bus": bus})()
    link._granted_pct = {}
    link.apply_force(ForceSettings(grip_torque_pct=100.0, arm_torque_pct=100.0))

    caps = link.torque_ceilings()
    assert caps["gripper"] == pytest.approx(50.0), "must report the EEPROM ceiling"
    assert caps["shoulder_pan"] == pytest.approx(100.0)


def test_an_unreadable_ceiling_is_reported_as_unknown_not_as_unlimited():
    """A cap invented here would look like it came from the arm."""
    from arm import ForceSettings, RealArm

    bus = FakeEffortBus(fail={"Torque_Limit", "Max_Torque_Limit"})
    link = object.__new__(RealArm)
    link.robot = type("R", (), {"bus": bus})()
    link._granted_pct = {}
    link.apply_force(ForceSettings())
    assert link.torque_ceilings() == {}


@needs_model
def test_a_torque_request_the_servo_will_not_grant_is_said_out_loud(studio):
    from arm import ForceSettings

    class Capped:
        torque = True

        def apply_force(self, force):
            pass

        def torque_ceilings(self):
            return dict.fromkeys(ARM_JOINTS, 100.0) | {"gripper": 50.0}

    studio.arm = Capped()
    studio.connected = True
    studio.force = ForceSettings(grip_torque_pct=100.0, arm_torque_pct=100.0)
    studio.push_force()

    warned = [e["message"] for e in studio.log if e["level"] == "warn"]
    assert any("gripper torque asked for 100% but the servo granted 50%" in m for m in warned)
    assert not any("arm torque asked" in m for m in warned), "arm was granted in full"

    force = studio.snapshot()["force"]
    assert force["granted_grip_torque"] == 50.0
    assert force["granted_arm_torque"] == 100.0


@needs_model
def test_an_unknown_ceiling_is_sent_as_null_so_the_page_cannot_invent_one(studio):
    assert studio.snapshot()["force"]["granted_grip_torque"] is None


@needs_model
def test_a_servo_fault_is_logged_once_by_name_and_again_when_it_clears(studio):
    from arm import Effort

    state = {"faults": ("overload",)}

    class Faulting:
        torque = True

        def read_effort(self):
            return {"gripper": Effort(load_pct=5.0, overload_pct=25.0, faults=state["faults"])}

    studio.arm = Faulting()
    studio.connected = True
    for _ in range(4):
        studio._effort_at = 0.0
        studio._sample_effort()

    errors = [e["message"] for e in studio.log if e["level"] == "error"]
    assert errors == ["gripper reports overload"], errors

    state["faults"] = ()
    studio._effort_at = 0.0
    studio._sample_effort()
    assert any("gripper cleared its fault" in e["message"] for e in studio.log)
