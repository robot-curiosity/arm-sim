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

"""Application state and the HTTP surface the browser talks to.

Deliberately the standard library only: `ThreadingHTTPServer` with a state endpoint
the page polls and a command endpoint it posts to. A control app at 10 Hz does not
need websockets, and not needing them means not needing a dependency.
"""

from __future__ import annotations

import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import runner
from arm import (
    MIN_ARM_TORQUE_PCT,
    MIN_GRIP_TORQUE_PCT,
    ForceError,
    ForceSettings,
    NoArm,
    RealArm,
)
from chain import Chain
from motion import (
    SHAPER_KINDS,
    MotionLimits,
    ProfileError,
    ShaperSettings,
    residual_vibration,
    shaper_impulses,
)
from state import ALL_JOINTS, ARM_JOINTS, Library, Macro, MacroStep, Pose

STATIC_DIR = Path(__file__).parent / "static"

# How long the browser can go silent before a live run is halted. Long enough to
# survive a slow poll, short enough that a closed tab does not leave the arm running.
WATCHDOG_S = 2.0

MAX_LOG = 200

# How often to ask the servos how hard they are working.
#
# Every sample is an extra transaction on the same serial bus the position reads use,
# and that bus is the one that says "There is no status packet!" when it gets crowded.
# Twice a second is plenty to watch a strain build -- the fault being watched for needs
# seconds of sustained load to trip -- and leaves the bus almost entirely to position.
EFFORT_PERIOD_S = 0.5


class Studio:
    """Everything the app knows, guarded by one lock."""

    def __init__(
        self,
        library: Library,
        chain: Chain,
        viewer: Any | None,
        table_z: float | None,
        table_margin: float,
        fps: float,
        limits: MotionLimits | None = None,
        force: ForceSettings | None = None,
        shaper: ShaperSettings | None = None,
    ):
        self.lock = threading.RLock()
        self.library = library
        self.chain = chain
        self.viewer = viewer
        self.table_z = table_z
        self.table_margin = table_margin
        self.fps = fps
        self.limits = limits or MotionLimits()
        self.force = force or ForceSettings()
        self.shaper = shaper or ShaperSettings()

        try:
            self.joint_limits = chain.joint_limits()
        except Exception:
            self.joint_limits = dict.fromkeys(ALL_JOINTS, (-180.0, 180.0))

        self.arm: Any = NoArm()
        self.connected = False
        self.port = ""
        self.connect_error = ""
        self.mirror = False

        start = library.poses.get("home")
        self.q = np.array(start.as_vector()) if start else np.zeros(len(ALL_JOINTS))

        self.run_thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.run_state: dict[str, Any] = _idle_run_state()
        self.log: list[dict[str, str]] = []
        self.last_poll = time.monotonic()

        self.effort: dict[str, Any] = {}
        self.effort_error = ""
        self._effort_at = 0.0
        self._straining: set[str] = set()
        self._faulted: dict[str, tuple[str, ...]] = {}
        self.torque_caps: dict[str, float] = {}

        self._render(force=True)

    # ---------- helpers ----------

    def note(self, message: str, level: str = "info") -> None:
        self.log.append({"t": time.strftime("%H:%M:%S"), "level": level, "message": message})
        del self.log[:-MAX_LOG]

    def _render(self, force: bool = False) -> None:
        if self.viewer is None:
            return
        try:
            self.viewer.display(self.q, self.chain.ee_xyz(self.q[: len(ARM_JOINTS)]))
        except Exception as exc:  # a dead viewer must not take the app down
            if force:
                self.note(f"viewer: {exc}", "warn")

    def set_q(self, q: np.ndarray) -> None:
        self.q = np.asarray(q, dtype=float).copy()
        self._render()

    def _shaper_snapshot(self) -> dict[str, Any]:
        s = self.shaper
        out: dict[str, Any] = {
            "enabled": s.enabled,
            "kind": s.kind,
            "freq_hz": s.freq_hz,
            "damping": s.damping,
            "kinds": list(SHAPER_KINDS),
            "adds_ms": 0.0,
            "residual": [],
        }
        if not s.enabled:
            return out
        try:
            times, amps = shaper_impulses(s)
        except ProfileError:
            return out
        out["adds_ms"] = float(times[-1] * 1000.0)
        # What the shaper still cancels if the real frequency is not the tuned one,
        # which is what a payload does. Shown so the choice of shaper is an informed
        # one rather than a guess.
        out["residual"] = [
            [round(f, 2), round(residual_vibration(times, amps, f, s.damping) * 100.0, 1)]
            for f in (s.freq_hz * r for r in (0.6, 0.8, 1.0, 1.25, 1.6))
        ]
        return out

    def snapshot(self) -> dict[str, Any]:
        q_arm = self.q[: len(ARM_JOINTS)]
        try:
            xyz = self.chain.ee_xyz(q_arm).tolist()
            clearance = self.chain.clearance_mm(q_arm)
        except Exception:
            xyz, clearance = [0.0, 0.0, 0.0], None

        return {
            "joints": {j: round(float(v), 3) for j, v in zip(ALL_JOINTS, self.q, strict=True)},
            "q": [round(float(v), 3) for v in self.q],
            "ee_xyz_m": [round(v, 5) for v in xyz],
            "clearance_mm": None if clearance is None else round(clearance, 1),
            "connected": self.connected,
            "port": self.port,
            "connect_error": self.connect_error,
            "torque": bool(getattr(self.arm, "torque", True)),
            "mirror": self.mirror,
            "table_z": self.table_z,
            "joint_names": list(ALL_JOINTS),
            "joint_limits": {j: list(v) for j, v in self.joint_limits.items()},
            "motion": {
                "vel": self.limits.vel_deg_s,
                "accel": self.limits.accel_deg_s2,
                "jerk": self.limits.jerk_deg_s3,
                "smooth": self.limits.smooth,
            },
            "shaper": self._shaper_snapshot(),
            "effort": {
                "joints": dict(self.effort),
                "error": self.effort_error,
                "supported": bool(self.connected),
            },
            "force": {
                "guard": self.force.guard_deg,
                "hold": self.force.hold_deg,
                "grip_torque": self.force.grip_torque_pct,
                "arm_torque": self.force.arm_torque_pct,
                "min_grip_torque": MIN_GRIP_TORQUE_PCT,
                "min_arm_torque": MIN_ARM_TORQUE_PCT,
                # None until a real arm has been asked. The UI must not invent one.
                "granted_grip_torque": self._granted_torque("gripper"),
                "granted_arm_torque": self._granted_torque("arm"),
            },
            "poses": {
                name: {
                    "joints": {k: round(v, 3) for k, v in p.joints.items()},
                    "ee_xyz_m": p.ee_xyz_m,
                    "clearance_mm": p.clearance_mm,
                    "recorded_at": p.recorded_at,
                }
                for name, p in sorted(self.library.poses.items())
            },
            "macros": {name: m.to_dict() for name, m in sorted(self.library.macros.items())},
            "run": dict(self.run_state),
            "log": self.log[-40:],
        }

    # ---------- hardware ----------

    def connect(self, port: str, arm_id: str | None) -> None:
        if self.connected:
            raise UserError("already connected")
        self.connect_error = ""
        try:
            self.arm = RealArm(port, arm_id)
        except Exception as exc:
            # Staying up unplugged is the whole point — surface it, do not crash.
            self.arm = NoArm(self.q)
            self.connect_error = str(exc)
            self.note(f"connect failed: {exc}", "error")
            raise UserError(f"could not connect: {exc}") from exc
        self.connected = True
        self.port = port
        self.set_q(self.arm.read())
        self.note(f"connected on {port}")
        # Torque_Limit is RAM, so it is back to full every time the arm is powered on.
        # Pushing it now means the configured ceiling is in force from the first move
        # rather than from the first time someone happens to touch the setting.
        self.push_force()

    def push_force(self) -> None:
        if not self.connected:
            return
        try:
            self.arm.apply_force(self.force)
        except Exception as exc:
            self.note(f"could not set torque limits: {exc}", "error")
            return

        # Read back, do not assume. lerobot's own configure() writes the gripper's
        # EEPROM Max_Torque_Limit down to 50% on every connect, so a request for more
        # than that is silently not granted -- and a UI reporting the request rather
        # than the grant would overstate the force the arm can apply.
        try:
            self.torque_caps = self.arm.torque_ceilings()
        except Exception as exc:
            # Swallowing this quietly would leave the panel reporting the request as
            # though it had been granted, which is the exact overstatement the
            # read-back exists to prevent.
            self.torque_caps = {}
            self.note(f"could not read back the torque ceilings: {exc}", "warn")

        for label, requested in (
            ("gripper", self.force.grip_torque_pct),
            ("arm", self.force.arm_torque_pct),
        ):
            granted = self._granted_torque(label)
            if granted is not None and granted < requested - 0.5:
                self.note(
                    f"{label} torque asked for {requested:.0f}% but the servo granted "
                    f"{granted:.0f}% — its Max_Torque_Limit is the lower ceiling",
                    "warn",
                )

    def _granted_torque(self, which: str) -> float | None:
        """The ceiling actually in force, or None when the servos did not say."""
        joints = ["gripper"] if which == "gripper" else list(ARM_JOINTS)
        values = [self.torque_caps[j] for j in joints if j in self.torque_caps]
        # The weakest joint is what the arm as a whole can manage.
        return min(values) if values else None

    def disconnect(self) -> None:
        if not self.connected:
            return
        self.stop_run()
        try:
            self.arm.close()
        finally:
            self.arm = NoArm(self.q)
            self.connected = False
            self.mirror = False
            # Stale load numbers on a disconnected arm would read as live ones.
            self.effort = {}
            self.effort_error = ""
            self._straining = set()
            self._faulted = {}
            self.torque_caps = {}
            self.note("disconnected — arm left holding position")

    # ---------- running ----------

    def start_run(self, macro_name: str, live: bool, time_scale: float) -> None:
        if self.run_state["active"]:
            raise UserError("a run is already in progress")
        macro = self.library.macros.get(macro_name)
        if macro is None:
            raise UserError(f"no macro named '{macro_name}'")
        if live and not self.connected:
            raise UserError("live run needs a connected arm")

        # Live runs plan from where the servos actually are; dry runs from the
        # virtual arm. Planning a live run from the sim would validate a path the
        # arm is not on.
        q_start = self.arm.read() if live else self.q.copy()

        try:
            plan = runner.plan(
                macro,
                self.library.poses,
                self.chain,
                q_start,
                fps=self.fps,
                table_z=self.table_z,
                table_margin=self.table_margin,
                limits=self.limits,
                shaper=self.shaper,
            )
        except runner.PreflightError as exc:
            self.run_state = _idle_run_state()
            self.run_state["error"] = exc.message
            self.run_state["error_step"] = exc.step_index
            self.note(f"macro '{macro_name}' blocked: {exc.message}", "error")
            raise UserError(exc.message) from exc

        target_arm = self.arm if live else NoArm(q_start)
        self.stop_flag = threading.Event()
        self.run_state = {
            "active": True,
            "live": live,
            "macro": macro_name,
            "step_index": -1,
            "iteration": 0,
            "repeat": macro.repeat,
            "fraction": 0.0,
            "error": "",
            "error_step": -1,
            "status": "running",
        }
        self.last_poll = time.monotonic()
        self.note(
            f"{'LIVE' if live else 'dry'} run of '{macro_name}' — "
            f"{plan.total_waypoints} waypoints, ~{plan.duration_s:.1f}s"
        )
        # Say when the profile overrode a duration, rather than silently taking
        # longer than the macro says it will.
        for warning in dict.fromkeys(plan.warnings):
            self.note(warning, "warn")

        self.run_thread = threading.Thread(
            target=self._run_worker, args=(plan, target_arm, live), daemon=True
        )
        self.run_thread.start()

    def _run_worker(self, plan: runner.Plan, target_arm: Any, live: bool) -> None:
        last_render = 0.0
        try:
            for event in runner.execute(plan, target_arm, self.stop_flag, force=self.force):
                with self.lock:
                    if event.q is not None:
                        self.q = np.asarray(event.q, dtype=float).copy()
                    if event.kind == "progress":
                        self.run_state["fraction"] = event.fraction
                        self.run_state["step_index"] = event.step_index
                        self.run_state["iteration"] = event.iteration
                    elif event.kind == "step_start":
                        self.run_state["step_index"] = event.step_index
                        self.run_state["iteration"] = event.iteration
                    elif event.kind == "note":
                        self.note(event.message, "warn")
                    elif event.kind == "aborted":
                        self.run_state["status"] = "aborted"
                        self.run_state["error"] = event.message
                        self.note(f"run aborted: {event.message}", "error")
                    elif event.kind == "done":
                        self.run_state["status"] = "done"
                        self.run_state["fraction"] = 1.0
                        self.note("run finished")

                # Throttled so meshcat is not asked to redraw faster than it can.
                now = time.perf_counter()
                if event.q is not None and now - last_render > 1 / 30:
                    last_render = now
                    with self.lock:
                        self._render()
        except Exception as exc:
            with self.lock:
                self.run_state["status"] = "aborted"
                self.run_state["error"] = str(exc)
                self.note(f"run failed: {exc}", "error")
        finally:
            with self.lock:
                self.run_state["active"] = False
                if live:
                    self.q = np.asarray(self.arm.read(), dtype=float).copy()
                self._render()

    def stop_run(self) -> None:
        self.stop_flag.set()
        thread = self.run_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    # ---------- background ----------

    def tick(self) -> None:
        """Mirror the real arm and enforce the watchdog. Called from a daemon thread."""
        with self.lock:
            running_live = self.run_state["active"] and self.run_state["live"]
            silent_for = time.monotonic() - self.last_poll
            should_mirror = self.mirror and self.connected and not self.run_state["active"]

        if running_live and silent_for > WATCHDOG_S:
            with self.lock:
                self.note(f"browser silent {silent_for:.1f}s — halting live run", "error")
            self.stop_run()
            return

        if should_mirror:
            try:
                q = self.arm.read()
            except Exception as exc:
                with self.lock:
                    self.mirror = False
                    self.note(f"mirror stopped: {exc}", "error")
                return
            with self.lock:
                self.set_q(q)

        self._sample_effort()

    def _sample_effort(self) -> None:
        """Ask the servos how hard they are working, and say so when it is too hard."""
        with self.lock:
            # Never during a live run. The run loop is writing waypoints on a clock,
            # and stealing bus time from it would show up as motion jitter -- which is
            # exactly the thing all the profiling work was for.
            if not self.connected or self.run_state["active"]:
                return
            if time.monotonic() - self._effort_at < EFFORT_PERIOD_S:
                return
            self._effort_at = time.monotonic()
            arm = self.arm

        try:
            reading = arm.read_effort()
            error = ""
        except Exception as exc:
            reading, error = {}, str(exc)

        with self.lock:
            self.effort = {
                joint: {
                    "load": round(e.load_pct, 1),
                    "overload": round(e.overload_pct, 1),
                    "strain": round(e.strain, 3),
                    "current_ma": None if e.current_ma is None else round(e.current_ma, 1),
                    "temp_c": e.temperature_c,
                    "faults": list(e.faults),
                }
                for joint, e in reading.items()
            }
            # A read failure is worth showing in the panel, but not worth a log line
            # every half second on a flaky bus.
            self.effort_error = error

            now = {j for j, e in reading.items() if e.straining}
            for joint in sorted(now - self._straining):
                pct = reading[joint].load_pct
                limit = reading[joint].overload_pct
                self.note(
                    f"{joint} straining at {abs(pct):.0f}% of torque — its overload "
                    f"trips at {limit:.0f}% and drops the motor off the bus",
                    "warn",
                )
            self._straining = now

            # A fault the servo is already reporting is not a prediction, so it is an
            # error rather than a warning -- and it names the cause, which until now
            # had to be inferred from the arm going quiet.
            faults = {j: e.faults for j, e in reading.items() if e.faults}
            for joint, names in sorted(faults.items()):
                if self._faulted.get(joint) != names:
                    self.note(f"{joint} reports {', '.join(names)}", "error")
            for joint in sorted(set(self._faulted) - set(faults)):
                self.note(f"{joint} cleared its fault")
            self._faulted = faults


class UserError(Exception):
    """Something the user did wrong. Returned as 400 with the message shown in the UI."""


def _idle_run_state() -> dict[str, Any]:
    return {
        "active": False,
        "live": False,
        "macro": "",
        "step_index": -1,
        "iteration": 0,
        "repeat": 1,
        "fraction": 0.0,
        "error": "",
        "error_step": -1,
        "status": "idle",
    }


# ---------------------------------------------------------------- commands


def handle_command(studio: Studio, body: dict[str, Any]) -> dict[str, Any]:
    cmd = body.get("cmd", "")

    with studio.lock:
        if cmd == "connect":
            studio.connect(body.get("port", "").strip(), body.get("id") or None)

        elif cmd == "disconnect":
            studio.disconnect()

        elif cmd == "torque":
            on = bool(body.get("on"))
            studio.arm.hold_torque() if on else studio.arm.release_torque()
            studio.note("torque engaged" if on else "torque released — support the arm")

        elif cmd == "mirror":
            studio.mirror = bool(body.get("on"))
            if studio.mirror and not studio.connected:
                studio.mirror = False
                raise UserError("mirroring needs a connected arm")

        elif cmd == "set_motion":
            if studio.run_state["active"]:
                # Limits are consumed at planning time, so changing them mid-run would
                # take effect on nothing while appearing to have taken effect.
                raise UserError("cannot change motion limits while a run is in progress")
            current = studio.limits
            try:
                proposed = MotionLimits(
                    vel_deg_s=float(body.get("vel", current.vel_deg_s)),
                    accel_deg_s2=float(body.get("accel", current.accel_deg_s2)),
                    jerk_deg_s3=float(body.get("jerk", current.jerk_deg_s3)),
                    smooth=bool(body.get("smooth", current.smooth)),
                )
                proposed.validate()
            except (TypeError, ValueError, ProfileError) as exc:
                raise UserError(str(exc)) from exc
            studio.limits = proposed
            studio.note(
                f"motion limits: {proposed.vel_deg_s:g}°/s, {proposed.accel_deg_s2:g}°/s², "
                f"{proposed.jerk_deg_s3:g}°/s³"
                + ("" if proposed.smooth else " (profile off — linear)")
            )

        elif cmd == "set_shaper":
            if studio.run_state["active"]:
                raise UserError("cannot change the shaper while a run is in progress")
            now = studio.shaper
            try:
                proposed = ShaperSettings(
                    enabled=bool(body.get("enabled", now.enabled)),
                    kind=str(body.get("kind", now.kind)),
                    freq_hz=float(body.get("freq_hz", now.freq_hz)),
                    damping=float(body.get("damping", now.damping)),
                )
                proposed.validate()
            except (TypeError, ValueError, ProfileError) as exc:
                raise UserError(str(exc)) from exc
            studio.shaper = proposed
            if proposed.enabled:
                times, _ = shaper_impulses(proposed)
                studio.note(
                    f"input shaping: {proposed.kind.upper()} at {proposed.freq_hz:g} Hz, "
                    f"ζ={proposed.damping:g} — adds {times[-1] * 1000:.0f} ms per move"
                )
            else:
                studio.note("input shaping off")

        elif cmd == "set_force":
            if studio.run_state["active"]:
                raise UserError("cannot change grip or torque while a run is in progress")
            now = studio.force
            try:
                proposed = ForceSettings(
                    guard_deg=float(body.get("guard", now.guard_deg)),
                    hold_deg=float(body.get("hold", now.hold_deg)),
                    grip_torque_pct=float(body.get("grip_torque", now.grip_torque_pct)),
                    arm_torque_pct=float(body.get("arm_torque", now.arm_torque_pct)),
                )
                proposed.validate()
            except (TypeError, ValueError, ForceError) as exc:
                raise UserError(str(exc)) from exc
            studio.force = proposed
            studio.push_force()
            studio.note(
                f"grip: guard {proposed.guard_deg:g}°, firmness {proposed.hold_deg:g}°, "
                f"torque {proposed.grip_torque_pct:g}% grip / {proposed.arm_torque_pct:g}% arm"
            )

        elif cmd == "set_joints":
            values = body.get("values")
            if not isinstance(values, list) or len(values) != len(ALL_JOINTS):
                raise UserError(f"set_joints needs {len(ALL_JOINTS)} values")
            if studio.run_state["active"]:
                raise UserError("cannot jog while a run is in progress")
            studio.mirror = False
            studio.set_q(np.array([float(v) for v in values]))

        elif cmd == "preview_pose":
            pose = _require_pose(studio, body.get("name", ""))
            if studio.run_state["active"]:
                raise UserError("cannot preview while a run is in progress")
            studio.mirror = False
            studio.set_q(np.array(pose.as_vector()))

        elif cmd == "record_pose":
            name = (body.get("name") or "").strip()
            if not name:
                raise UserError("a pose needs a name")
            # From the servos when plugged in, from the virtual arm otherwise. This is
            # the one command whose meaning genuinely depends on hardware.
            q = studio.arm.read() if studio.connected else studio.q.copy()
            q_arm = q[: len(ARM_JOINTS)]
            transform = studio.chain.fk(q_arm)
            studio.library.poses[name] = Pose(
                name=name,
                joints=dict(zip(ALL_JOINTS, [float(v) for v in q], strict=True)),
                ee_xyz_m=[round(float(v), 5) for v in transform[:3, 3]],
                ee_rotation=[[round(float(v), 6) for v in row] for row in transform[:3, :3]],
                clearance_mm=(
                    None
                    if studio.chain.clearance_mm(q_arm) is None
                    else round(studio.chain.clearance_mm(q_arm), 1)
                ),
            )
            studio.library.save_poses()
            source = "arm" if studio.connected else "virtual arm"
            studio.note(f"recorded pose '{name}' from the {source}")

        elif cmd == "delete_pose":
            name = body.get("name", "")
            _require_pose(studio, name)
            used_by = [
                m.name
                for m in studio.library.macros.values()
                if any(s.kind == "goto" and s.pose == name for s in m.steps)
            ]
            if used_by and not body.get("force"):
                raise UserError(f"'{name}' is used by macro(s): {', '.join(used_by)}")
            del studio.library.poses[name]
            studio.library.save_poses()
            studio.note(f"deleted pose '{name}'")

        elif cmd == "save_macro":
            name = (body.get("name") or "").strip()
            if not name:
                raise UserError("a macro needs a name")
            macro = Macro(
                name=name,
                repeat=int(body.get("repeat", 1)),
                steps=[MacroStep.from_dict(s) for s in body.get("steps", [])],
            )
            problems = macro.validate(studio.library.pose_names())
            if problems:
                raise UserError("; ".join(problems))
            studio.library.macros[name] = macro
            studio.library.save_macros()
            studio.note(f"saved macro '{name}' ({len(macro.steps)} steps ×{macro.repeat})")

        elif cmd == "delete_macro":
            name = body.get("name", "")
            if name not in studio.library.macros:
                raise UserError(f"no macro named '{name}'")
            del studio.library.macros[name]
            studio.library.save_macros()
            studio.note(f"deleted macro '{name}'")

        elif cmd == "run":
            studio.start_run(
                body.get("macro", ""),
                bool(body.get("live")),
                float(body.get("time_scale", 1.0)),
            )

        elif cmd == "stop":
            pass  # handled outside the lock, below

        else:
            raise UserError(f"unknown command '{cmd}'")

    # stop_run joins the worker thread, which needs the lock to finish its last event.
    if cmd == "stop":
        studio.stop_run()
        with studio.lock:
            studio.note("stopped by user", "warn")

    with studio.lock:
        return studio.snapshot()


def _require_pose(studio: Studio, name: str) -> Pose:
    pose = studio.library.poses.get(name)
    if pose is None:
        raise UserError(f"no pose named '{name}'")
    return pose


# ---------------------------------------------------------------- http


def make_handler(studio: Studio, meshcat_url: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # 10 Hz of access logs helps nobody
            pass

        def _send(self, code: int, payload: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]

            if path == "/state":
                with studio.lock:
                    studio.last_poll = time.monotonic()
                    snap = studio.snapshot()
                snap["meshcat_url"] = meshcat_url
                self._json(200, snap)
                return

            name = "index.html" if path == "/" else path.lstrip("/")
            target = (STATIC_DIR / name).resolve()
            if not target.is_file() or STATIC_DIR.resolve() not in target.parents:
                self._send(404, b"not found", "text/plain")
                return
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send(200, target.read_bytes(), ctype)

        def do_POST(self):  # noqa: N802
            if self.path.split("?", 1)[0] != "/command":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as exc:
                self._json(400, {"error": f"bad JSON: {exc}"})
                return

            try:
                snap = handle_command(studio, body)
            except UserError as exc:
                with studio.lock:
                    snap = studio.snapshot()
                snap["error"] = str(exc)
                self._json(400, snap)
                return
            except Exception as exc:
                with studio.lock:
                    studio.note(f"internal error: {exc}", "error")
                    snap = studio.snapshot()
                snap["error"] = f"internal error: {exc}"
                self._json(500, snap)
                return

            snap["meshcat_url"] = meshcat_url
            self._json(200, snap)

    return Handler


def serve(studio: Studio, meshcat_url: str, host: str, port: int) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(studio, meshcat_url))
    httpd.daemon_threads = True

    def background():
        # This thread runs the watchdog, so it must outlive any single failure --
        # but a swallowed exception here would hide the watchdog silently dying.
        # Report it, and only repeat the message when the fault changes.
        last_fault = ""
        while True:
            try:
                studio.tick()
                last_fault = ""
            except Exception as exc:
                fault = f"{type(exc).__name__}: {exc}"
                if fault != last_fault:
                    last_fault = fault
                    with studio.lock:
                        studio.note(f"background tick failed: {fault}", "error")
            time.sleep(0.05)

    threading.Thread(target=background, daemon=True).start()
    return httpd
