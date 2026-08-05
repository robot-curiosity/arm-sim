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

"""Data model for SO-101 Studio: taught poses and the macros built from them.

Pure data and validation — no IO beyond reading and writing the two JSON files, and
no knowledge of kinematics, hardware, or the browser.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# Bus order. The gripper is last and is deliberately never treated as an arm joint.
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_JOINTS = [*ARM_JOINTS, "gripper"]

STEP_KINDS = ("goto", "grip", "wait")

# Jaw angles for the named grip values, matching so101_poses.py defaults.
OPEN_VALUE = 90.0
CLOSE_VALUE = 0.0

DEFAULT_DURATION = 2.0
MAX_DURATION = 60.0
MAX_WAIT = 300.0
MAX_REPEAT = 1000


class ValidationError(ValueError):
    """A pose or macro is malformed. Carries a message meant for the user."""


@dataclass
class Pose:
    """A configuration taught by hand and stored as joint angles.

    Joint angles, not Cartesian coordinates: replaying angles reproduces the taught
    configuration exactly, including the claw direction. Cartesian replay goes
    through IK, which is redundant on this arm and can land in a different
    configuration that happens to put the gripper in the same place.

    `ee_xyz_m`, `ee_rotation` and `clearance_mm` are derived from the joints and are
    stored only so the UI can show them without a solver. They are never replayed.
    """

    name: str
    joints: dict[str, float]
    ee_xyz_m: list[float] | None = None
    ee_rotation: list[list[float]] | None = None
    clearance_mm: float | None = None
    recorded_at: str = ""

    def __post_init__(self) -> None:
        missing = [j for j in ALL_JOINTS if j not in self.joints]
        if missing:
            raise ValidationError(f"pose '{self.name}' is missing joints: {', '.join(missing)}")
        self.joints = {j: float(self.joints[j]) for j in ALL_JOINTS}
        if not self.recorded_at:
            self.recorded_at = datetime.now().isoformat(timespec="seconds")

    def as_vector(self) -> list[float]:
        return [self.joints[j] for j in ALL_JOINTS]

    def to_dict(self) -> dict[str, Any]:
        """Serialize in the exact shape so101_poses.py already reads and writes."""
        out: dict[str, Any] = {"joints": dict(self.joints), "recorded_at": self.recorded_at}
        if self.clearance_mm is not None:
            out["clearance_mm"] = self.clearance_mm
        if self.ee_rotation is not None:
            out["ee_rotation"] = self.ee_rotation
        if self.ee_xyz_m is not None:
            out["ee_xyz_m"] = self.ee_xyz_m
        return out

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> Pose:
        if "joints" not in raw:
            raise ValidationError(f"pose '{name}' has no 'joints' key")
        return cls(
            name=name,
            joints=raw["joints"],
            ee_xyz_m=raw.get("ee_xyz_m"),
            ee_rotation=raw.get("ee_rotation"),
            clearance_mm=raw.get("clearance_mm"),
            recorded_at=raw.get("recorded_at", ""),
        )


@dataclass
class MacroStep:
    """One instruction. `kind` decides which of the remaining fields apply.

    Kept as a single class rather than a subclass per kind so the JSON stays flat and
    hand-editable, which matters more here than type purity.
    """

    kind: str
    pose: str | None = None  # goto
    value: float | str | None = None  # grip: number, "open" or "close"
    seconds: float = 0.0  # wait
    duration: float = DEFAULT_DURATION  # goto travel time
    stop_if_empty: bool = False  # grip: halt when the jaws closed on nothing

    def jaw_target(self) -> float:
        """Resolve a grip value to a jaw angle in degrees."""
        if self.value == "open":
            return OPEN_VALUE
        if self.value == "close":
            return CLOSE_VALUE
        return float(self.value)  # type: ignore[arg-type]

    def describe(self) -> str:
        if self.kind == "goto":
            return f"goto {self.pose} ({self.duration:g}s)"
        if self.kind == "wait":
            return f"wait {self.seconds:g}s"
        label = self.value if isinstance(self.value, str) else f"{float(self.value):g}°"
        return f"grip {label}" + (" [stop if empty]" if self.stop_if_empty else "")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.kind == "goto":
            out["pose"] = self.pose
            out["duration"] = self.duration
        elif self.kind == "grip":
            out["value"] = self.value
            out["duration"] = self.duration
            if self.stop_if_empty:
                out["stop_if_empty"] = True
        elif self.kind == "wait":
            out["seconds"] = self.seconds
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MacroStep:
        return cls(
            kind=raw.get("kind", ""),
            pose=raw.get("pose"),
            value=raw.get("value"),
            seconds=float(raw.get("seconds", 0.0)),
            duration=float(raw.get("duration", DEFAULT_DURATION)),
            stop_if_empty=bool(raw.get("stop_if_empty", False)),
        )

    def validate(self, pose_names: set[str]) -> str | None:
        """Return why this step is unusable, or None if it is fine."""
        if self.kind not in STEP_KINDS:
            return f"unknown step kind '{self.kind}'"

        if self.kind == "goto":
            if not self.pose:
                return "goto step has no pose"
            if self.pose not in pose_names:
                return f"no pose named '{self.pose}'"
            if not 0 < self.duration <= MAX_DURATION:
                return f"duration must be between 0 and {MAX_DURATION:g}s"

        elif self.kind == "grip":
            if isinstance(self.value, str):
                if self.value not in ("open", "close"):
                    return f"grip value must be a number, 'open' or 'close', not '{self.value}'"
            elif self.value is None:
                return "grip step has no value"
            else:
                try:
                    jaw = float(self.value)
                except (TypeError, ValueError):
                    return f"grip value '{self.value}' is not a number"
                if not 0.0 <= jaw <= 100.0:
                    return f"grip angle {jaw:g} is outside 0-100"
            if not 0 < self.duration <= MAX_DURATION:
                return f"duration must be between 0 and {MAX_DURATION:g}s"

        elif self.kind == "wait":
            if not 0 <= self.seconds <= MAX_WAIT:
                return f"wait must be between 0 and {MAX_WAIT:g}s"

        return None


@dataclass
class Macro:
    name: str
    steps: list[MacroStep] = field(default_factory=list)
    repeat: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {"repeat": self.repeat, "steps": [s.to_dict() for s in self.steps]}

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> Macro:
        return cls(
            name=name,
            repeat=int(raw.get("repeat", 1)),
            steps=[MacroStep.from_dict(s) for s in raw.get("steps", [])],
        )

    def validate(self, pose_names: set[str]) -> list[str]:
        """Return one message per problem, prefixed with the step number."""
        problems = []
        if not 1 <= self.repeat <= MAX_REPEAT:
            problems.append(f"repeat must be between 1 and {MAX_REPEAT}")
        if not self.steps:
            problems.append("macro has no steps")
        for i, step in enumerate(self.steps, start=1):
            problem = step.validate(pose_names)
            if problem is not None:
                problems.append(f"step {i}: {problem}")
        return problems


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    """Write via a temp file and replace, so a crash mid-write cannot truncate
    poses.json. Those poses cost real hardware time and cannot be regenerated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


class Library:
    """Poses and macros on disk, kept in the format the CLI scripts expect."""

    def __init__(self, poses_path: Path, macros_path: Path):
        self.poses_path = Path(poses_path)
        self.macros_path = Path(macros_path)
        self.poses: dict[str, Pose] = {}
        self.macros: dict[str, Macro] = {}

    def load(self) -> None:
        self.poses = {}
        if self.poses_path.exists():
            raw = json.loads(self.poses_path.read_text())
            self.poses = {name: Pose.from_dict(name, body) for name, body in raw.items()}

        self.macros = {}
        if self.macros_path.exists():
            raw = json.loads(self.macros_path.read_text())
            self.macros = {name: Macro.from_dict(name, body) for name, body in raw.items()}

    def save_poses(self) -> None:
        _atomic_write(self.poses_path, {n: p.to_dict() for n, p in sorted(self.poses.items())})

    def save_macros(self) -> None:
        _atomic_write(self.macros_path, {n: m.to_dict() for n, m in sorted(self.macros.items())})

    def pose_names(self) -> set[str]:
        return set(self.poses)
