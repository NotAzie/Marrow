# epistemic/text_grounding.py

**Purpose:** Parse multi-word relational text-environment commands and lift concrete object/location strings into goal-conditioned semantic roles without leaking hidden simulator state.

**Signature:**
- `parse_relational_action(action) -> tuple[str, dict]`
- `lift_action_roles(observation, action) -> tuple[str, dict]`

**Inputs:** Non-empty `action` string and structured `Observation` (or dict with `entities`).

**Outputs:** Normalized relational `(verb_schema, roles)` and lifted role-feature dict (`role.primary`, `role.secondary`, `role.target_visible`, `role.in_goal_room`).

**Failure modes:** Empty or non-string `action` raises `ValueError`.

**Invariant:** Role lifting uses strictly agent-visible `observation.entities` (`goal`, `agent`, `room_state`) and never accesses hidden environment state or gold sequences.
