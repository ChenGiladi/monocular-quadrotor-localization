"""Physical six-DOF MuJoCo quadrotor and a declared reference-data boundary.

Coordinates are world/body x forward, y left, z up at the initial attitude.
The onboard optical frame is x right, y down, z forward. ``camera_pose`` maps
optical coordinates to world coordinates. Distances are metres and times seconds.

``state`` is exact simulation state for the low-level controller/diagnostics,
not an implemented visual-inertial odometry estimate. ``render`` returns RGB
only. ``reference`` is privileged and is the sole high-level depth/object API.
The other drone follows prescribed, non-reactive mocap kinematics; our drone
has a free joint and moves only through four force/torque motor actuators.
There is no rotor aerodynamics, propeller lag, wind or ground-effect model.

MuJoCo interfaces: https://mujoco.readthedocs.io/en/stable/XMLreference.html
and https://mujoco.readthedocs.io/en/stable/python.html .
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class SimConfig:
    """Simulation settings; control_dt must be an integer multiple of dt."""

    seed: int = 0
    dt: float = 0.005
    control_dt: float = 0.1
    width: int = 160
    height: int = 120
    duration: float = 12.0

    def __post_init__(self) -> None:
        if self.dt <= 0 or self.control_dt <= 0 or self.duration <= 0:
            raise ValueError("dt, control_dt and duration must be positive")
        if self.width < 16 or self.height < 16:
            raise ValueError("Render dimensions must be at least 16 pixels")
        ratio = self.control_dt / self.dt
        if not np.isclose(ratio, round(ratio), atol=1e-9):
            raise ValueError("control_dt must be an integer multiple of dt")


class QuadrotorSim:
    """Deterministic seeded scene, motor dynamics and lazy offscreen rendering.

    ``reset()`` and ``step(target_velocity)`` return a state dictionary.
    ``state()``: position (3), velocity (3), rotation (3,3 body-to-world),
    body_angular_velocity (3), quaternion_wxyz (4), motor_thrusts (4), time.
    ``render()``: uint8 RGB array (height,width,3).
    ``reference(include_depth=True)``: exact state, obstacle records, contacts,
    contact/collision booleans, goal, K, camera_pose and optional axial depth.
    ``intrinsics()``: 3x3 pinhole K in pixels, no distortion.
    ``camera_pose()``: 4x4 optical-to-world transform.

    Every obstacle's ``half_extents`` encloses its complete collision geometry;
    ``radius`` is the conservative circumscribing-sphere radius. The separate
    ``horizontal_radius`` is not a safe general 3D replacement for that radius.
    Contact flags record all ego contacts during the latest control interval,
    including a contact that separates before the interval ends.
    """

    mass = 1.0
    gravity = 9.81
    arm = 0.17
    yaw_coefficient = 0.025
    max_motor_thrust = 6.0
    fovy = 60.0
    ego_radius = 0.26

    def __init__(self, config: SimConfig | None = None):
        self.config = config or SimConfig()
        self._renderer: mujoco.Renderer | None = None
        self._rng = np.random.default_rng(self.config.seed)
        self._cross_x = float(3.1 + self._rng.uniform(-0.25, 0.25))
        self._cross_speed = float(self._rng.uniform(0.42, 0.62))
        self._cross_time = float(self._rng.uniform(4.2, 5.2))
        self.goal = np.array([7.5, 0.0, 1.2], dtype=float)
        # Side trunks/crowns leave an open central corridor. Jitter is fixed at
        # construction and resets reproduce the same scene and crossing path.
        self._trees = []
        for index, (x, y) in enumerate(((2.1, 2.1), (2.8, -2.1), (5.0, 2.0), (5.7, -2.0))):
            self._trees.append((f"tree_{index}", x + self._rng.uniform(-0.12, 0.12), y))
        self.model = mujoco.MjModel.from_xml_string(self._xml())
        self.data = mujoco.MjData(self.model)
        self._ego_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ego")
        self._cross_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "crossing_drone")
        self._mocap_id = int(self.model.body_mocapid[self._cross_id])
        self._camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "onboard")
        self._ego_geoms = set(np.flatnonzero(self.model.geom_bodyid == self._ego_id).tolist())
        xy = np.array([[self.arm, self.arm], [-self.arm, self.arm], [-self.arm, -self.arm], [self.arm, -self.arm]])
        signs = np.array([1.0, -1.0, 1.0, -1.0])
        allocation = np.vstack([np.ones(4), xy[:, 1], -xy[:, 0], self.yaw_coefficient * signs])
        self._allocation_inverse = np.linalg.inv(allocation)
        self._interval_contacts: list[dict[str, Any]] = []
        self.reset()

    def _xml(self) -> str:
        trees = "\n".join(
            f'''<body name="{name}" pos="{x:.8f} {y:.8f} 0">
              <geom name="{name}_trunk" type="cylinder" pos="0 0 1.15" size="0.20 1.15" rgba="0.34 0.20 0.08 1"/>
              <geom name="{name}_crown" type="ellipsoid" pos="0 0 2.65" size="0.65 0.65 0.85" rgba="0.12 0.38 0.10 1"/>
            </body>''' for name, x, y in self._trees
        )
        sites, rotors, motors = [], [], []
        for i, (x, y, sign) in enumerate(((self.arm, self.arm, 1), (-self.arm, self.arm, -1), (-self.arm, -self.arm, 1), (self.arm, -self.arm, -1))):
            sites.append(f'<site name="rotor_{i}" pos="{x} {y} 0" size="0.01"/>')
            rotors.append(f'<geom name="rotor_visual_{i}" type="cylinder" pos="{x} {y} 0.015" size="0.07 0.008" rgba="0.1 0.12 0.15 1" contype="0" conaffinity="0"/>')
            motors.append(f'<motor name="motor_{i}" site="rotor_{i}" gear="0 0 1 0 0 {sign*self.yaw_coefficient}" ctrllimited="true" ctrlrange="0 {self.max_motor_thrust}"/>')
        return f'''<mujoco model="uav_temporal_uncertainty">
          <compiler angle="radian"/>
          <option timestep="{self.config.dt}" gravity="0 0 -{self.gravity}" integrator="implicitfast"/>
          <visual><global offwidth="{self.config.width}" offheight="{self.config.height}"/><map znear="0.01" zfar="30"/></visual>
          <asset>
            <texture name="ground_texture" type="2d" builtin="checker" width="256" height="256" rgb1="0.28 0.32 0.22" rgb2="0.38 0.39 0.28"/>
            <material name="ground_material" texture="ground_texture" texrepeat="12 12"/>
          </asset>
          <default><geom friction="0.8 0.01 0.001" solref="0.01 1"/></default>
          <worldbody>
            <light pos="0 0 8" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
            <light pos="8 -5 6" dir="-1 0 -1" diffuse="0.5 0.5 0.5"/>
            <geom name="floor" type="plane" size="14 9 0.1" material="ground_material"/>
            {trees}
            <body name="crossing_drone" mocap="true" pos="{self._cross_x} {-self._cross_speed*self._cross_time} 1.2">
              <geom name="cross_body" type="box" size="0.22 0.22 0.07" rgba="0.85 0.15 0.05 1"/>
              <geom name="cross_arm_x" type="capsule" fromto="-0.28 0 0 0.28 0 0" size="0.025" rgba="0.85 0.15 0.05 1"/>
              <geom name="cross_arm_y" type="capsule" fromto="0 -0.28 0 0 0.28 0" size="0.025" rgba="0.85 0.15 0.05 1"/>
            </body>
            <body name="ego" pos="0 0 1.2">
              <freejoint name="ego_free"/>
              <inertial pos="0 0 0" mass="{self.mass}" diaginertia="0.02 0.02 0.04"/>
              <geom name="ego_body" type="box" size="0.14 0.10 0.045" rgba="0.15 0.35 0.75 1"/>
              <geom name="ego_arm_0" type="capsule" fromto="{-self.arm} {-self.arm} 0 {self.arm} {self.arm} 0" size="0.015" rgba="0.15 0.15 0.15 1"/>
              <geom name="ego_arm_1" type="capsule" fromto="{-self.arm} {self.arm} 0 {self.arm} {-self.arm} 0" size="0.015" rgba="0.15 0.15 0.15 1"/>
              {''.join(sites)} {''.join(rotors)}
              <camera name="onboard" pos="0.24 0 0.02" xyaxes="0 -1 0 0 0 1" fovy="{self.fovy}"/>
            </body>
          </worldbody>
          <actuator>{''.join(motors)}</actuator>
        </mujoco>'''

    def reset(self) -> dict[str, Any]:
        """Reset to the same seeded scene, hovering initial state and time zero."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [0, 0, 1.2]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.data.ctrl[:] = self.mass * self.gravity / 4
        self._interval_contacts = []
        self._set_crossing_drone(0.0)
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def _set_crossing_drone(self, time: float) -> None:
        self.data.mocap_pos[self._mocap_id] = [self._cross_x, self._cross_speed * (time - self._cross_time), 1.2]
        self.data.mocap_quat[self._mocap_id] = [1, 0, 0, 0]

    def state(self) -> dict[str, Any]:
        """Exact physical state; copies prevent callers changing simulator state."""
        return {
            "position": self.data.qpos[:3].copy(),
            "velocity": self.data.qvel[:3].copy(),
            "rotation": self.data.xmat[self._ego_id].reshape(3, 3).copy(),
            "body_angular_velocity": self.data.qvel[3:6].copy(),
            "quaternion_wxyz": self.data.qpos[3:7].copy(),
            "motor_thrusts": self.data.ctrl.copy(),
            "time": float(self.data.time),
        }

    def _motor_control(self, target_velocity: np.ndarray) -> np.ndarray:
        rotation = self.data.xmat[self._ego_id].reshape(3, 3)
        acceleration = np.clip(2.8 * (target_velocity - self.data.qvel[:3]), [-4, -4, -3], [4, 4, 3])
        force = self.mass * (acceleration + np.array([0.0, 0.0, self.gravity]))
        desired_z = force / np.linalg.norm(force)
        # Fixed yaw zero; the attitude tilts the thrust vector for lateral motion.
        desired_y = np.cross(desired_z, np.array([1.0, 0.0, 0.0]))
        desired_y /= np.linalg.norm(desired_y)
        desired_x = np.cross(desired_y, desired_z)
        desired_rotation = np.column_stack([desired_x, desired_y, desired_z])
        skew_error = 0.5 * (desired_rotation.T @ rotation - rotation.T @ desired_rotation)
        angle_error = np.array([skew_error[2, 1], skew_error[0, 2], skew_error[1, 0]])
        torque = -np.array([2.0, 2.0, 0.8]) * angle_error - np.array([0.32, 0.32, 0.22]) * self.data.qvel[3:6]
        thrust = max(0.0, float(force @ rotation[:, 2]))
        return np.clip(self._allocation_inverse @ np.r_[thrust, torque], 0.0, self.max_motor_thrust)

    def step(self, target_velocity: np.ndarray) -> dict[str, Any]:
        """Advance one control interval using a world-frame velocity command.

        The inner controller is recomputed each physics step. Rotor saturation
        is physical; velocity commands are bounded to +/-2 m/s per axis.
        No position, velocity or orientation of the ego body is overwritten.
        """
        target = np.asarray(target_velocity, dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("target_velocity must be a finite three-vector")
        target = np.clip(target, -2.0, 2.0)
        self._interval_contacts = []
        for _ in range(round(self.config.control_dt / self.config.dt)):
            self._set_crossing_drone(float(self.data.time))
            self.data.ctrl[:] = self._motor_control(target)
            mujoco.mj_step(self.model, self.data)
            for contact in self._contacts_now():
                pair = (contact["geom1"], contact["geom2"])
                if not any((old["geom1"], old["geom2"]) == pair for old in self._interval_contacts):
                    self._interval_contacts.append(contact)
        # mj_step leaves derived positions from the pre-integration stage.
        # Refresh them so camera/state/contact arrays share the returned time.
        self._set_crossing_drone(float(self.data.time))
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def _contacts_now(self) -> list[dict[str, Any]]:
        contacts = []
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if int(contact.geom1) not in self._ego_geoms and int(contact.geom2) not in self._ego_geoms:
                continue
            contacts.append({
                "geom1": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)),
                "geom2": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)),
                "position": contact.pos.copy(),
                "distance": float(contact.dist),
                "time": float(self.data.time),
            })
        return contacts

    def _get_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.config.height, width=self.config.width)
        return self._renderer

    def render(self) -> np.ndarray:
        """Render RGB from the onboard camera; never substitutes reference depth."""
        renderer = self._get_renderer()
        renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera="onboard")
        return renderer.render().copy()

    def intrinsics(self) -> np.ndarray:
        """K for pixel-centre indices (0,0) to (width-1,height-1)."""
        focal = self.config.height / (2 * np.tan(np.deg2rad(self.fovy) / 2))
        return np.array([[focal, 0, (self.config.width - 1) / 2], [0, focal, (self.config.height - 1) / 2], [0, 0, 1.0]])

    def camera_pose(self) -> np.ndarray:
        """Return T_world_optical; OpenGL y-up/z-back is converted explicitly."""
        transform = np.eye(4)
        transform[:3, :3] = self.data.cam_xmat[self._camera_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        transform[:3, 3] = self.data.cam_xpos[self._camera_id]
        return transform

    def reference(self, include_depth: bool = True) -> dict[str, Any]:
        """PRIVILEGED reference truth. Depth is axial metres, not ray range.

        Geometry/IDs/poses returned here must not enter an RGB-only operational
        estimator. include_depth=False avoids rendering for diagnostic planners.
        """
        obstacles = []
        for name, x, y in self._trees:
            half_extents = np.array([0.65, 0.65, 1.75])
            obstacles.append({
                "id": name, "position": np.array([x, y, 1.75]),
                "velocity": np.zeros(3), "rotation": np.eye(3),
                "half_extents": half_extents, "radius": float(np.linalg.norm(half_extents)),
                "horizontal_radius": 0.65, "dynamic": False,
            })
        half_extents = np.array([0.305, 0.305, 0.07])
        obstacles.append({
            "id": "crossing_drone", "position": self.data.xpos[self._cross_id].copy(),
            "velocity": np.array([0.0, self._cross_speed, 0.0]),
            "rotation": np.eye(3), "half_extents": half_extents,
            "radius": float(np.linalg.norm(half_extents)),
            "horizontal_radius": float(np.linalg.norm(half_extents[:2])), "dynamic": True,
        })
        contacts = self._interval_contacts or self._contacts_now()
        result = {
            "state": self.state(), "obstacles": obstacles,
            "contact": bool(contacts), "collision": bool(contacts),
            "contacts": contacts, "goal": self.goal.copy(),
            "intrinsics": self.intrinsics(), "camera_pose": self.camera_pose(),
            "reference_only": True,
        }
        if include_depth:
            renderer = self._get_renderer()
            renderer.enable_depth_rendering()
            renderer.update_scene(self.data, camera="onboard")
            result["depth"] = renderer.render().copy()
            renderer.disable_depth_rendering()
        return result

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self) -> "QuadrotorSim":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
