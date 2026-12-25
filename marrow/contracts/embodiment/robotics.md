# embodiment/robotics.py

**Purpose:** Implement SE(2)/SE(3) transforms, planar FK and Damped-Least-Squares IK, anti-windup PID control, and safety-clamped `SafeActuatorBus` with E-stop and deadman watchdog.

**Signature:**
- `se2_transform(x, y, theta)`
- `se3_transform(x, y, z, roll=0.0, pitch=0.0, yaw=0.0)`
- `planar_fk(link_lengths, joint_angles, base_xy=(0.0, 0.0), base_theta=0.0)`
- `planar_ik(link_lengths, target_xy, initial_angles=None, base_xy=(0.0, 0.0), base_theta=0.0, max_iters=60, tol=1e-4, damping=0.05)`
- `PIDController(kp, ki=0.0, kd=0.0, u_min=-1.0, u_max=1.0, i_clamp=1.0)`
- `ActuatorSpec(name, q_min=-pi, q_max=pi, v_max=4.0, tau_max=10.0)`
- `SafeActuatorBus(specs, watchdog_timeout_s=0.5)`
- `VisualServoController(kp_x=0.35, kp_y=0.35, max_step=0.12, deadband=0.02)`
- `safety_envelope_check(joint_angles, joint_limits, velocities=(), max_vel=4.0)`

**Inputs:** Rigid poses, link lengths, joint targets, PID setpoints/measurements, time steps `dt`, and `ActuatorSpec` safety caps.

**Outputs:** Homogeneous transform matrices, FK poses, converged IK joint angles, bounded PID outputs, and clamped actuator states.

**Failure modes:** Commands under active E-stop or exceeding `watchdog_timeout_s` raise `RuntimeError`; mismatched lengths or non-positive `dt` raise `ValueError`.

**Invariant:** `SafeActuatorBus` never outputs position, velocity, or torque exceeding `ActuatorSpec` caps and zeros all motion upon E-stop or watchdog expiry.
