"""Robotics abstraction: SE(2)/SE(3) transforms, planar FK & Damped-Least-Squares IK, anti-windup PID, safety-clamped ActuatorBus, E-stop latch, and deadman watchdog. Contract: contracts/embodiment/robotics.md"""

import math
import time
from dataclasses import dataclass


def se2_transform(x, y, theta):
    """Build 3x3 homogeneous SE(2) rigid transform matrix."""
    c, s = math.cos(float(theta)), math.sin(float(theta))
    return [
        [c, -s, float(x)],
        [s, c, float(y)],
        [0.0, 0.0, 1.0],
    ]


def se3_transform(x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    """Build 4x4 homogeneous SE(3) rigid transform matrix from XYZ translation and RPY Euler angles."""
    cr, sr = math.cos(float(roll)), math.sin(float(roll))
    cp, sp = math.cos(float(pitch)), math.sin(float(pitch))
    cy, sy = math.cos(float(yaw)), math.sin(float(yaw))
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, float(x)],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, float(y)],
        [-sp, cp * sr, cp * cr, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def planar_fk(link_lengths, joint_angles, base_xy=(0.0, 0.0), base_theta=0.0):
    """Compute forward kinematics returning joint link `(x, y)` positions and end-effector pose `(ex, ey, phi)`."""
    if len(link_lengths) != len(joint_angles) or not link_lengths:
        raise ValueError("link_lengths and joint_angles must be equal non-empty sequences")
    x, y = float(base_xy[0]), float(base_xy[1])
    phi = float(base_theta)
    points = [(x, y)]
    for length, q in zip(link_lengths, joint_angles):
        phi += float(q)
        x += float(length) * math.cos(phi)
        y += float(length) * math.sin(phi)
        points.append((x, y))
    return {"end_effector": (x, y, phi), "joint_positions": points}


def planar_ik(
    link_lengths,
    target_xy,
    initial_angles=None,
    base_xy=(0.0, 0.0),
    base_theta=0.0,
    max_iters=60,
    tol=1e-4,
    damping=0.05,
):
    """Solve planar multi-link inverse kinematics via Damped Least-Squares (Levenberg-Marquardt) Jacobian."""
    n = len(link_lengths)
    if n < 1:
        raise ValueError("link_lengths must be non-empty")
    q = [float(v) for v in initial_angles] if initial_angles is not None else [0.1] * n
    if len(q) != n:
        raise ValueError("initial_angles length mismatch")
    tx, ty = float(target_xy[0]), float(target_xy[1])

    err = float("inf")
    cur_damping = max(1e-4, float(damping))
    for it in range(int(max_iters)):
        fk = planar_fk(link_lengths, q, base_xy=base_xy, base_theta=base_theta)
        ex, ey, _ = fk["end_effector"]
        dx, dy = tx - ex, ty - ey
        err = math.hypot(dx, dy)
        if err <= tol:
            return {"converged": True, "angles": q, "error": round(err, 6), "iterations": it}

        # Analytic 2xN geometric Jacobian rows jx, jy
        jx = [0.0] * n
        jy = [0.0] * n
        cum_angles = []
        acc = float(base_theta)
        for angle in q:
            acc += angle
            cum_angles.append(acc)
        for j in range(n):
            sx = 0.0
            sy = 0.0
            for k in range(j, n):
                sx -= float(link_lengths[k]) * math.sin(cum_angles[k])
                sy += float(link_lengths[k]) * math.cos(cum_angles[k])
            jx[j] = sx
            jy[j] = sy

        # Adaptive Levenberg-Marquardt: (J J^T + lambda^2 I) y = e with backtracking damping adjustment
        accepted = False
        for _ in range(4):
            lam2 = cur_damping ** 2
            a00 = sum(jx[j] * jx[j] for j in range(n)) + lam2
            a01 = sum(jx[j] * jy[j] for j in range(n))
            a11 = sum(jy[j] * jy[j] for j in range(n)) + lam2
            det = a00 * a11 - a01 * a01
            if abs(det) < 1e-12:
                cur_damping = min(10.0, cur_damping * 2.5)
                continue
            y0 = (a11 * dx - a01 * dy) / det
            y1 = (-a01 * dx + a00 * dy) / det
            q_cand = [((q[j] + (jx[j] * y0 + jy[j] * y1) + math.pi) % (2.0 * math.pi)) - math.pi for j in range(n)]
            fk_cand = planar_fk(link_lengths, q_cand, base_xy=base_xy, base_theta=base_theta)
            err_cand = math.hypot(tx - fk_cand["end_effector"][0], ty - fk_cand["end_effector"][1])
            if err_cand <= err + 1e-9:
                q = q_cand
                cur_damping = max(1e-4, cur_damping * 0.7)
                accepted = True
                break
            cur_damping = min(10.0, cur_damping * 2.5)
        if not accepted:
            break

    fk = planar_fk(link_lengths, q, base_xy=base_xy, base_theta=base_theta)
    err = math.hypot(tx - fk["end_effector"][0], ty - fk["end_effector"][1])
    return {"converged": err <= tol, "angles": q, "error": round(err, 6), "iterations": int(max_iters)}


class PIDController:
    """Discrete anti-windup PID controller with derivative-on-measurement."""

    def __init__(self, kp, ki=0.0, kd=0.0, u_min=-1.0, u_max=1.0, i_clamp=1.0):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.u_min = float(u_min)
        self.u_max = float(u_max)
        self.i_clamp = abs(float(i_clamp))
        self._integral = 0.0
        self._prev_meas = None

    def reset(self):
        self._integral = 0.0
        self._prev_meas = None

    def step(self, setpoint, measurement, dt=0.05):
        if dt <= 0:
            raise ValueError("dt must be > 0")
        err = float(setpoint) - float(measurement)
        self._integral = max(-self.i_clamp, min(self.i_clamp, self._integral + err * float(dt)))
        d_meas = 0.0 if self._prev_meas is None else (float(measurement) - self._prev_meas) / float(dt)
        self._prev_meas = float(measurement)
        raw_u = self.kp * err + self.ki * self._integral - self.kd * d_meas
        return max(self.u_min, min(self.u_max, raw_u))


@dataclass(frozen=True)
class ActuatorSpec:
    """Joint hardware limits for position, velocity, and torque safety saturation."""

    name: str
    q_min: float = -math.pi
    q_max: float = math.pi
    v_max: float = 4.0
    tau_max: float = 10.0


class SafeActuatorBus:
    """Hardware-guarded multi-joint actuator bus with limits, E-stop latch, and deadman watchdog."""

    def __init__(self, specs, watchdog_timeout_s=0.5):
        if not specs:
            raise ValueError("specs must be non-empty")
        self.specs = {s.name: s for s in specs}
        self.watchdog_timeout_s = float(watchdog_timeout_s)
        self.estop_active = False
        self.estop_reason = None
        self._positions = {s.name: 0.0 for s in specs}
        self._velocities = {s.name: 0.0 for s in specs}
        self._torques = {s.name: 0.0 for s in specs}
        self._last_heartbeat = time.monotonic()

    def trigger_estop(self, reason="manual_estop"):
        """Engage hardware E-stop latch immediately, zeroing all velocities and torques."""
        self.estop_active = True
        self.estop_reason = str(reason)
        for k in self._velocities:
            self._velocities[k] = 0.0
            self._torques[k] = 0.0
        return {"estop": True, "reason": self.estop_reason}

    def clear_estop(self):
        self.estop_active = False
        self.estop_reason = None
        self._last_heartbeat = time.monotonic()

    def check_watchdog(self, now=None):
        """Engage deadman E-stop if elapsed time since last command exceeds `watchdog_timeout_s`."""
        cur = time.monotonic() if now is None else float(now)
        if cur - self._last_heartbeat > self.watchdog_timeout_s:
            return self.trigger_estop("watchdog_timeout")
        return {"estop": self.estop_active, "reason": self.estop_reason}

    def command_positions(self, targets, dt=0.05, now=None):
        """Apply joint targets subject to E-stop, position limits, velocity caps, and torque clamps."""
        cur_t = time.monotonic() if now is None else float(now)
        if dt <= 0:
            raise ValueError("dt must be > 0")
        if cur_t - self._last_heartbeat > self.watchdog_timeout_s and not self.estop_active:
            self.trigger_estop("watchdog_timeout")
        if self.estop_active:
            raise RuntimeError(f"actuator command rejected under E-stop ({self.estop_reason})")
        self._last_heartbeat = cur_t

        clamped_events = {}
        for name, raw_q in targets.items():
            if name not in self.specs:
                raise KeyError(f"unknown actuator {name!r}")
            spec = self.specs[name]
            q_des = max(spec.q_min, min(spec.q_max, float(raw_q)))
            max_step = spec.v_max * float(dt)
            delta = q_des - self._positions[name]
            if abs(delta) > max_step:
                delta = math.copysign(max_step, delta)
                clamped_events[name] = "velocity_clamped"
            elif abs(float(raw_q) - q_des) > 1e-9:
                clamped_events[name] = "position_clamped"
            new_q = self._positions[name] + delta
            vel = delta / float(dt)
            tau = max(-spec.tau_max, min(spec.tau_max, vel * 1.5))
            self._positions[name] = new_q
            self._velocities[name] = vel
            self._torques[name] = tau

        return {
            "positions": dict(self._positions),
            "velocities": dict(self._velocities),
            "torques": dict(self._torques),
            "clamped": clamped_events,
        }

    def state(self):
        return {
            "estop_active": self.estop_active,
            "estop_reason": self.estop_reason,
            "positions": dict(self._positions),
            "velocities": dict(self._velocities),
            "torques": dict(self._torques),
        }


class VisualServoController:
    """Closed-loop image-based visual servoing (IBVS) converting pixel target centroid error `[0..1]` to workspace deltas."""

    def __init__(self, kp_x=0.35, kp_y=0.35, max_step=0.12, deadband=0.02):
        self.kp_x = float(kp_x)
        self.kp_y = float(kp_y)
        self.max_step = abs(float(max_step))
        self.deadband = abs(float(deadband))

    def compute_delta(self, target_centroid, goal_cx=0.5, goal_cy=0.5):
        """Compute bounded `(dx, dy)` workspace motion vector directly from camera `target_centroid` pixels."""
        if not isinstance(target_centroid, dict) or "cx_norm" not in target_centroid or "cy_norm" not in target_centroid:
            return {"acquired": False, "dx": 0.0, "dy": 0.0, "pixel_error": None}
        ex = float(target_centroid["cx_norm"]) - float(goal_cx)
        ey = float(goal_cy) - float(target_centroid["cy_norm"])
        err = math.hypot(ex, ey)
        if err <= self.deadband:
            return {"acquired": True, "aligned": True, "dx": 0.0, "dy": 0.0, "pixel_error": round(err, 6)}
        dx = max(-self.max_step, min(self.max_step, self.kp_x * ex))
        dy = max(-self.max_step, min(self.max_step, self.kp_y * ey))
        return {"acquired": True, "aligned": False, "dx": round(dx, 6), "dy": round(dy, 6), "pixel_error": round(err, 6)}


def safety_envelope_check(joint_angles, joint_limits, velocities=(), max_vel=4.0):
    """Phase 23 formal kinematic joint-limit and velocity envelope check."""
    if len(joint_angles) != len(joint_limits):
        raise ValueError("joint_angles and joint_limits must have equal length")
    violations = []
    for idx, (q, (lo, hi)) in enumerate(zip(joint_angles, joint_limits)):
        qf = float(q)
        if not math.isfinite(qf) or qf < float(lo) or qf > float(hi):
            violations.append({"joint": idx, "type": "position_limit", "value": qf, "bounds": (float(lo), float(hi))})
    for idx, v in enumerate(velocities or ()):
        vf = float(v)
        if not math.isfinite(vf) or abs(vf) > float(max_vel):
            violations.append({"joint": idx, "type": "velocity_limit", "value": vf, "max_vel": float(max_vel)})
    return {"safe": len(violations) == 0, "violations": violations}
