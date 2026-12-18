"""Controlled scenario extensions; original pilot simulator is unchanged.

The four families are geometric motion variations within one synthetic domain,
not four independent visual domains. RGB is the only visual observation API.
``reference`` and ``reference_geom_mask`` expose privileged current-time truth
for supervision, scoring and diagnostic oracle runs only. The actor is a
prescribed, non-reactive mocap body; ego dynamics and contacts are inherited
unchanged from the six-DOF, four-motor simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .simulation import QuadrotorSim, SimConfig


FAMILIES = ("lateral", "reverse", "diagonal", "braking_turn")


@dataclass(frozen=True)
class StudySimConfig(SimConfig):
    """Independent seed streams: null layout/actor seeds use ``seed``.

    ``appearance_seed`` changes lights, earth/vegetation colours and ground
    texture scale only. ``layout_seed`` changes tree positions. ``actor_seed``
    changes the crossing parameters. JSON serialization uses dataclasses.asdict.
    """

    family: str = "lateral"
    appearance_seed: int = 0
    layout_seed: int | None = None
    actor_seed: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        for name in ("seed", "appearance_seed", "layout_seed", "actor_seed"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, np.integer)) or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or an allowed null seed")
        if self.appearance_seed is None:
            raise ValueError("appearance_seed cannot be null")


class StudySim(QuadrotorSim):
    """Seeded scenes with analytic crossing velocity and diagnostic labels."""

    def __init__(self, config: StudySimConfig | None = None):
        config = config or StudySimConfig()
        if not isinstance(config, StudySimConfig):
            raise TypeError("StudySim requires StudySimConfig")
        super().__init__(config)

    def _xml(self) -> str:
        cfg = self.config
        actor_rng = np.random.default_rng(cfg.seed if cfg.actor_seed is None else cfg.actor_seed)
        layout_rng = np.random.default_rng(cfg.seed if cfg.layout_seed is None else cfg.layout_seed)
        appearance_rng = np.random.default_rng(cfg.appearance_seed)
        # Draw the same parameter set regardless of family, permitting paired
        # comparisons of path shape without changing the other random factors.
        self._cross_x = float(actor_rng.uniform(2.85, 3.35))
        self._cross_speed = float(actor_rng.uniform(0.42, 0.62))
        self._cross_time = float(actor_rng.uniform(4.2, 5.2))
        self._diagonal_speed = float(actor_rng.uniform(-0.16, 0.16))
        self._turn_speed = float(actor_rng.uniform(0.18, 0.30))
        self._turn_width = float(actor_rng.uniform(0.65, 0.95))
        bases = ((2.1, 2.1), (2.8, -2.1), (5.0, 2.0), (5.7, -2.0))
        self._trees = [
            (f"tree_{index}", x + float(layout_rng.uniform(-0.30, 0.30)),
             y + float(layout_rng.uniform(-0.20, 0.20)))
            for index, (x, y) in enumerate(bases)
        ]
        root = ET.fromstring(super()._xml())
        root.set("model", "uav_controlled_motion_study")

        def numbers(values: np.ndarray) -> str:
            return " ".join(f"{float(value):.8f}" for value in values)

        for index, light in enumerate(root.findall("./worldbody/light")):
            intensity = appearance_rng.uniform(0.65, 0.95) if index == 0 else appearance_rng.uniform(0.25, 0.55)
            light.set("diffuse", numbers(np.full(3, intensity)))
        texture = root.find("./asset/texture[@name='ground_texture']")
        texture.set("rgb1", numbers(appearance_rng.uniform([0.20, 0.24, 0.16], [0.34, 0.38, 0.26])))
        texture.set("rgb2", numbers(appearance_rng.uniform([0.34, 0.35, 0.25], [0.48, 0.49, 0.37])))
        repeat = appearance_rng.uniform(8.0, 18.0)
        root.find("./asset/material[@name='ground_material']").set("texrepeat", f"{repeat:.8f} {repeat:.8f}")
        for name, _, _ in self._trees:
            body = root.find(f"./worldbody/body[@name='{name}']")
            trunk = appearance_rng.uniform([0.22, 0.16, 0.07], [0.38, 0.28, 0.16])
            crown = appearance_rng.uniform([0.08, 0.25, 0.07], [0.18, 0.45, 0.18])
            body.find(f"./geom[@name='{name}_trunk']").set("rgba", numbers(np.r_[trunk, 1.0]))
            body.find(f"./geom[@name='{name}_crown']").set("rgba", numbers(np.r_[crown, 1.0]))
        # The detector's red actor material and all collision geometry are
        # deliberately unchanged; actor colour generalization is not tested.
        return ET.tostring(root, encoding="unicode")

    def _actor_kinematics(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Analytic mocap generator; internal simulator truth, not a sensor."""
        tau = float(time) - self._cross_time
        speed = self._cross_speed
        family = self.config.family
        x, y = self._cross_x, speed * tau
        vx, vy = 0.0, speed
        if family == "reverse":
            y, vy = -y, -speed
        elif family == "diagonal":
            x += self._diagonal_speed * tau
            vx = self._diagonal_speed
        elif family == "braking_turn":
            width = self._turn_width
            scaled = tau / width
            # Stable log(cosh), with both x and y anchored at the crossing
            # point when tau=0. C-infinity position and velocity, no jump.
            log_cosh = float(np.logaddexp(scaled, -scaled) - np.log(2.0))
            bend = 0.5 * (tau + width * log_cosh)
            x += self._turn_speed * bend
            vx = self._turn_speed * 0.5 * (1.0 + np.tanh(scaled))
            y = speed * (0.6 * tau - 0.4 * width * log_cosh)
            vy = speed * (0.6 - 0.4 * np.tanh(scaled))
        return np.array([x, y, 1.2]), np.array([vx, vy, 0.0])

    def _set_crossing_drone(self, time: float) -> None:
        position, _ = self._actor_kinematics(time)
        self.data.mocap_pos[self._mocap_id] = position
        self.data.mocap_quat[self._mocap_id] = [1, 0, 0, 0]

    def reference(self, include_depth: bool = True) -> dict[str, Any]:
        """Privileged current-time truth; dynamic velocity matches path derivative."""
        result = super().reference(include_depth=include_depth)
        _, velocity = self._actor_kinematics(float(self.data.time))
        result["obstacles"][-1]["velocity"] = velocity
        return result

    def reference_geom_mask(self, body_name: str = "crossing_drone") -> np.ndarray:
        """PRIVILEGED visible-body mask, including descendants; bool H x W.

        For label/detector diagnostics only. This is rasterized visible truth,
        not an amodal mask and not an input to an RGB-only detector/estimator.
        Renderer mode is restored to RGB even if segmentation rendering fails.
        """
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Unknown body: {body_name}")
        descendants = {body_id}
        for candidate in range(self.model.nbody):
            parent = candidate
            while parent > 0 and parent not in descendants:
                parent = int(self.model.body_parentid[parent])
            if parent in descendants:
                descendants.add(candidate)
        geom_ids = np.flatnonzero(np.isin(self.model.geom_bodyid, list(descendants)))
        renderer = self._get_renderer()
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(self.data, camera="onboard")
            segmentation = renderer.render().copy()
        finally:
            renderer.disable_segmentation_rendering()
            renderer.disable_depth_rendering()
        return (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(segmentation[..., 0], geom_ids)
