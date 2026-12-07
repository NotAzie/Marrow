# embodiment/world.py

**Purpose:** Provide a closed-loop interactive embodied mobile-manipulator Gymnasium `ConsequentialEnv` pairing actuators, kinematics, obstacles, RGB camera, 16-beam LiDAR, tactile contact, and acoustic collision signals.

**Signature:**
- `EmbodimentEnv(step_limit=40)`

**Inputs:** Episodic seed variations and embodied actions (`ik_move_to_block`, `ik_move_to_goal`, `grasp`, `release`, incremental moves, `estop_reset`).

**Outputs:** Non-leaky `Observation` and `StepResult` values exposing visual target centroids, LiDAR scans, tactile contact, predicates (`ee.at_block`, `ee.at_goal`, `gripper.holding`, `block.at_goal`), and external scores.

**Failure modes:** Exhausting `step_limit` sets `truncated=True`; obstacle intersections emit acoustic collision pings and increment `collisions`.

**Invariant:** Private workspace/oracle state never leaks into `Observation`, keeping `EmbodimentEnv` valid for both classical control and Phase 0 `UnifiedWorldModel` planners.
