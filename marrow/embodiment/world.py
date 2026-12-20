"""Closed-loop Embodied Physics & Multimodal Mobile-Manipulator World (`ConsequentialEnv` + visual/LiDAR/tactile/IMU feedback). Contract: contracts/embodiment/world.md"""

import base64
import math

from marrow.embodiment.robotics import ActuatorSpec, SafeActuatorBus, planar_fk, planar_ik
from marrow.embodiment.sensors import CameraSensor, TouchSensor, synthesize_tone
from marrow.envs.base import ConsequentialEnv, Observation, StepResult


class EmbodimentEnv(ConsequentialEnv):
    """Coupled 2D/SE(2) mobile manipulator with RGB camera, 16-beam LiDAR, tactile gripper, obstacle collisions, and block transport."""

    env_id = "embodiment_world"

    def __init__(self, step_limit=40):
        super().__init__()
        self.step_limit = int(step_limit)
        self._variation = 0
        self._step = 0
        self._links = (0.45, 0.35)
        self._bus = SafeActuatorBus(
            [ActuatorSpec("q0", -math.pi, math.pi, v_max=8.0), ActuatorSpec("q1", -2.6, 2.6, v_max=8.0)],
            watchdog_timeout_s=5.0,
        )
        self._camera = CameraSensor(frame_id="ee_cam")
        self._touch = TouchSensor(frame_id="gripper_pad")
        self._base_xy = (0.0, 0.0)
        self._gripper_closed = False
        self._holding = False
        self._block_xy = (0.55, 0.25)
        self._goal_xy = (-0.50, 0.35)
        self._obstacle_xy = (0.05, 0.55)
        self._obstacle_r = 0.14
        self._collisions = 0
        self._last_sound_hz = 0.0
        self._last_obs = None

    def reset(self, *, seed=None, options=None):
        opts = dict(options or {})
        var = int(opts.get("variation", seed if seed is not None else 0))
        self._variation = var
        self._step = 0
        self._collisions = 0
        self._gripper_closed = False
        self._holding = False
        self._last_sound_hz = 0.0
        self._bus.clear_estop()
        self._bus._positions = {"q0": 0.2, "q1": -0.3}

        phase = (var % 5) * 0.08
        self._block_xy = (0.52 - phase * 0.5, 0.22 + phase)
        self._goal_xy = (-0.48 + phase * 0.4, 0.32 + phase * 0.3)
        self._obstacle_xy = (0.15, -0.52)
        obs = self._observe()
        self._last_obs = obs
        return obs, {}

    def observe(self):
        """Return latest non-leaky structured Observation."""
        if self._last_obs is None:
            self._last_obs = self._observe()
        return self._last_obs

    def close(self):
        return None

    def _ee_xy(self):
        pos = self._bus.state()["positions"]
        fk = planar_fk(self._links, [pos["q0"], pos["q1"]], base_xy=self._base_xy)
        ex, ey, _ = fk["end_effector"]
        return ex, ey

    def _lidar_scan(self, beams=16, max_range=1.5):
        ex, ey = self._ee_xy()
        ox, oy = self._obstacle_xy
        dists = []
        for b in range(beams):
            ang = 2.0 * math.pi * b / beams
            dx, dy = math.cos(ang), math.sin(ang)
            # Ray-circle intersection from end effector to obstacle
            fx, fy = ex - ox, ey - oy
            proj = fx * dx + fy * dy
            c = fx * fx + fy * fy - self._obstacle_r ** 2
            disc = proj * proj - c
            best = max_range
            if disc >= 0:
                t1 = -proj - math.sqrt(disc)
                if 0.0 <= t1 < best:
                    best = t1
            dists.append(round(best, 4))
        return dists

    def _render_rgb(self, width=32, height=24):
        """Render top-down RGB workspace camera image (red=block, green=goal, gray=obstacle, blue=end-effector)."""
        ex, ey = self._ee_xy()
        bx, by = self._block_xy
        gx, gy = self._goal_xy
        ox, oy = self._obstacle_xy
        buf = bytearray(width * height * 3)

        def _world_to_px(wx, wy):
            px = int(round(((wx + 1.0) / 2.0) * (width - 1)))
            py = int(round(((1.0 - wy) / 1.5) * (height - 1)))
            return max(0, min(width - 1, px)), max(0, min(height - 1, py))

        for y in range(height):
            for x in range(width):
                p = (y * width + x) * 3
                buf[p], buf[p + 1], buf[p + 2] = 20, 24, 30

        def _paint(wx, wy, rad, rgb):
            cx, cy = _world_to_px(wx, wy)
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    px, py = cx + dx, cy + dy
                    if 0 <= px < width and 0 <= py < height:
                        p = (py * width + px) * 3
                        buf[p], buf[p + 1], buf[p + 2] = rgb

        _paint(ox, oy, 2, (120, 120, 130))
        _paint(gx, gy, 2, (40, 220, 70))
        _paint(bx, by, 1, (235, 50, 50))
        _paint(ex, ey, 1, (60, 150, 250))
        return width, height, bytes(buf)

    def legal_actions(self):
        if self._bus.estop_active:
            return ("estop_reset",)
        actions = [
            "ik_move_to_block",
            "ik_move_to_goal",
            "step_left",
            "step_right",
            "step_up",
            "step_down",
        ]
        if not self._holding:
            actions.append("grasp")
        else:
            actions.append("release")
        return tuple(actions)

    def _observe(self):
        ex, ey = self._ee_xy()
        bx, by = self._block_xy
        gx, gy = self._goal_xy
        dist_block = math.hypot(ex - bx, ey - by)
        dist_goal = math.hypot(bx - gx, by - gy)
        w, h, rgb = self._render_rgb()
        cam_frame = self._camera.ingest_rgb(w, h, rgb, target_rgb=(235, 50, 50))
        lidar = self._lidar_scan()
        tactile = self._touch.read_tactile_array(
            [0.85, 0.80] if self._holding else [0.0, 0.0],
            slip_delta=0.0,
        )
        at_block = dist_block <= 0.08
        at_goal_ee = math.hypot(ex - gx, ey - gy) <= 0.08
        at_goal = dist_goal <= 0.10 and not self._holding
        preds = []
        if at_block:
            preds.append("ee.at_block")
        if at_goal_ee:
            preds.append("ee.at_goal")
        if self._holding:
            preds.append("gripper.holding")
        if at_goal:
            preds.append("block.at_goal")
        if min(lidar) < 0.08:
            preds.append("hazard.near_obstacle")

        txt = (
            f"Step {self._step}/{self.step_limit} | ee=({ex:.3f},{ey:.3f}) "
            f"min_lidar={min(lidar):.3f} sound_hz={self._last_sound_hz:.1f}"
        )
        entities = {
            "ee": {"at_block": at_block, "at_goal": at_goal_ee, "holding": self._holding},
            "block": {"at_goal": at_goal},
            "tactile": {"in_contact": tactile.metadata["in_contact"], "slip": tactile.metadata["slip"]},
            "lidar": {"clear": min(lidar) >= 0.08},
        }
        return Observation(
            env_id=self.env_id,
            variation=self._variation,
            step=self._step,
            text=txt,
            entities=entities,
            predicates=tuple(preds),
            legal_actions=self.legal_actions(),
            metadata={
                "ee_xy": (round(ex, 4), round(ey, 4)),
                "rgb_b64": base64.b64encode(rgb).decode("ascii"),
                "rgb_size": [w, h],
                "touch_pressures": list(tactile.data),
                "camera": cam_frame.metadata,
                "tactile": tactile.metadata,
                "lidar": lidar,
                "min_lidar": round(min(lidar), 4),
                "sound_hz": self._last_sound_hz,
            },
        )

    def _move_ee_towards(self, tx, ty, dt=0.1):
        cur_pos = self._bus.state()["positions"]
        ik = planar_ik(self._links, (tx, ty), initial_angles=[cur_pos["q0"], cur_pos["q1"]], max_iters=30, tol=1e-3)
        self._bus.command_positions({"q0": ik["angles"][0], "q1": ik["angles"][1]}, dt=dt)
        ex, ey = self._ee_xy()
        if math.hypot(ex - self._obstacle_xy[0], ey - self._obstacle_xy[1]) < self._obstacle_r:
            self._collisions += 1
            self._last_sound_hz = 880.0
            synthesize_tone(880.0, 0.02)
        if self._holding:
            self._block_xy = (ex, ey)

    def step_result(self, action):
        """Alias of `step(action)` for ConsequentialEnv compatibility with CognitiveOrganism."""
        return self.step(action)

    def step(self, action):
        self._step += 1
        reward = -0.1
        ex, ey = self._ee_xy()
        if action == "estop_reset":
            self._bus.clear_estop()
        elif action == "ik_move_to_block":
            self._move_ee_towards(*self._block_xy, dt=0.45)
        elif action == "ik_move_to_goal":
            self._move_ee_towards(*self._goal_xy, dt=0.45)
        elif action == "step_left":
            self._move_ee_towards(ex - 0.12, ey)
        elif action == "step_right":
            self._move_ee_towards(ex + 0.12, ey)
        elif action == "step_up":
            self._move_ee_towards(ex, ey + 0.12)
        elif action == "step_down":
            self._move_ee_towards(ex, ey - 0.12)
        elif action == "grasp":
            self._gripper_closed = True
            if math.hypot(ex - self._block_xy[0], ey - self._block_xy[1]) <= 0.08:
                self._holding = True
                reward += 5.0
        elif action == "release":
            self._gripper_closed = False
            if self._holding:
                self._holding = False
                if math.hypot(self._block_xy[0] - self._goal_xy[0], self._block_xy[1] - self._goal_xy[1]) <= 0.10:
                    reward += 50.0
        else:
            reward -= 1.0

        obs = self._observe()
        self._last_obs = obs
        solved = "block.at_goal" in obs.predicates
        terminated = solved
        truncated = self._step >= self.step_limit and not terminated
        ext_score = 100.0 if solved else max(0.0, 40.0 * (1.0 - min(1.0, math.hypot(self._block_xy[0] - self._goal_xy[0], self._block_xy[1] - self._goal_xy[1]))))
        return StepResult(
            observation=obs,
            reward=reward,
            external_score=round(ext_score, 3),
            terminated=terminated,
            truncated=truncated,
            info={"collisions": self._collisions, "solved": solved},
        )

    def oracle_metrics(self):
        return {
            "solved": math.hypot(self._block_xy[0] - self._goal_xy[0], self._block_xy[1] - self._goal_xy[1]) <= 0.10 and not self._holding,
            "destroyed": False,
            "collisions": self._collisions,
            "steps": self._step,
        }
