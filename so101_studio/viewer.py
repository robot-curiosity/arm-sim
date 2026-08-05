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

"""The rendered arm, via meshcat.

Meshcat runs its own small web server and pushes geometry to a browser over a
websocket. The studio page embeds that server's page in an iframe rather than
reimplementing a 3D viewer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Viewer:
    """A meshcat scene holding the arm, a table plane, and a gripper marker."""

    def __init__(self, urdf_path: str | Path, mesh_dir: str | Path, table_z: float | None = None):
        import meshcat.geometry as g
        import pinocchio as pin
        from pinocchio.visualize import MeshcatVisualizer

        self._g = g
        model, collision_model, visual_model = pin.buildModelsFromUrdf(str(urdf_path), str(mesh_dir))
        self.viz = MeshcatVisualizer(model, collision_model, visual_model)
        self.viz.initViewer(open=False)
        self.viz.loadViewerModel()
        self.url = self.viz.viewer.url()

        self.viz.viewer["/Background"].set_property("top_color", [0.10, 0.11, 0.13])
        self.viz.viewer["/Background"].set_property("bottom_color", [0.04, 0.04, 0.05])

        self._marker = self.viz.viewer["studio/gripper"]
        self._marker.set_object(g.Sphere(0.012), g.MeshLambertMaterial(color=0x4ADE80, opacity=0.9))

        self.set_table(table_z)

    def set_table(self, table_z: float | None) -> None:
        """Draw (or clear) the table plane. Purely a visual aid — the planner's table
        check is independent of this."""
        node = self.viz.viewer["studio/table"]
        if table_z is None:
            node.delete()
            return
        node.set_object(
            self._g.Box([1.2, 1.2, 0.004]),
            self._g.MeshLambertMaterial(color=0x334155, opacity=0.55, transparent=True),
        )
        transform = np.eye(4)
        transform[2, 3] = table_z
        node.set_transform(transform)

    def display(self, q_deg: np.ndarray, ee_xyz: np.ndarray | None = None) -> None:
        """Pose the arm. `q_deg` is in ALL_JOINTS order, degrees."""
        self.viz.display(np.deg2rad(np.asarray(q_deg, dtype=float)))
        if ee_xyz is not None:
            transform = np.eye(4)
            transform[:3, 3] = ee_xyz
            self._marker.set_transform(transform)
