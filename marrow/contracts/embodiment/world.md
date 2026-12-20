# embodiment/world.py

**Purpose:** Provide a closed-loop interactive embodied mobile-manipulator Gymnasium `ConsequentialEnv` pairing actuators, kinematics, obstacles, RGB camera, 16-beam LiDAR, tactile contact, and acoustic collision signals.

**Signature:**
- `EmbodimentEnv(step_limit=40)`

**Inputs:** Episodic seed variations and embodied actions (`ik_move_to_block`, `ik_move_to_goal`, `grasp`, `release`, incremental moves, `estop_reset`).

**Outputs:** Non-leaky `Observation` and `StepResult` values exposing raw RGB camera buffers (`rgb_b64`, `rgb_size`), visual target centroids, 16-beam LiDAR scans, raw tactile pressure arrays (`touch_pressures`), predicates (`ee.at_block`, `ee.at_goal`, `gripper.holding`, `block.at_goal`), and external scores.

**Failure modes:** Exhausting `step_limit` sets `truncated=True`; obstacle intersections emit acoustic collision pings and increment `collisions`.

**Invariant:** Private workspace/oracle coordinates (`block_xy`, `goal_xy`) never leak into `Observation.text` or `Observation.metadata`, keeping `EmbodimentEnv` valid for both classical control and Perception->Representation->WorldModel cognitive loops.
