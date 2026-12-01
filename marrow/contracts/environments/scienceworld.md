# environments/scienceworld.md

**Purpose:** Adapt the optional, externally maintained ScienceWorld simulator
to a small stateful episode interface without recreating its environment or
evaluator.

**Signature:** `Episode(step_limit=100, server_path=None, record_experience=False)`,
`reset(task_name, variation=0, simplifications="")`,
`benchmark_metadata(task_name)`,
`gold_action_sequence(task_name, variation=0, simplifications="")`, `actions()`,
`step(action)`, `close()`, `__enter__()`, `__exit__(exc_type, exc_value, traceback)`

**Inputs:** `step_limit` — positive maximum step count; `server_path` — optional
path to the ScienceWorld JAR; `task_name` — supported ScienceWorld task;
`variation` — explicit non-negative task variation; `simplifications` — the
simulator's simplification string; `action` — a non-empty command string;
`benchmark_metadata` retrieves the selected task's official split;
`gold_action_sequence` retrieves the simulator-provided reference actions for
an explicit task variation;
`record_experience` — whether to append sourced transition records to MARROW's
episodic store and make them available to its empirical world model.

**Outputs:** `benchmark_metadata` returns the simulator version and official
train/development/test variation lists; `gold_action_sequence` returns reference
action strings. Both calls invalidate any active episode and do not record
experience. `reset` and `step` return detached records containing the action,
text observation, reward, simulator `done` flag, task score, move count, task
name, variation, task description, and current valid action strings. `actions`
returns the simulator's current valid action strings. The adapter exposes the
environment score but does not infer a separate success Boolean from `done`.
When `record_experience=True`, each completed step also returns its durable
`experience_id`; its episodic event records environment/version, task
variation, `action_source="external_caller"`, and the world-model transition.
The world-model state includes the observation, valid actions, reward, score,
move count, termination, simulator version, task variation, simplifications,
and step limit. Its `ok` field means only that the command appeared in the
prior valid-action list; it is not task success.

**Failure modes:** Invalid input raises `ValueError`; calls before reset or
after close, or steps after the simulator reports `done`, raise `RuntimeError`.
If the optional `scienceworld` package is missing, construction raises
`RuntimeError` with the installation command. Simulator, JVM, and API errors
propagate; a JVM that does not exit within ten seconds of close raises the
process wait error. A failed reset leaves the adapter inactive. If durable
memory append fails after a simulator step, the error propagates and the
external simulator remains advanced; the adapter cannot roll back that step.
World-model validation and episodic-store errors propagate rather than being
silently treated as successful recording.

**Invariant:** Dynamics, observations, action legality, score, and termination
come from the pinned ScienceWorld package. Variations are explicit for
reproducibility; `done` is not treated as success because the simulator also
uses it for step-limit termination. For the pinned release, close also closes
the launched JVM's stdin and temporary object-tree directory because its
public close method leaves both to implicit cleanup. Experience recording is
opt-in and writes append-only events that the existing exact-key world model
can query; it does not connect simulator control to `run_tick`, establish
autonomous policy competence, or demonstrate transfer beyond ScienceWorld.
Recorded interactions share the selected episodic store and world-model
history with other events; use an isolated `MARROW_DATA` root for benchmarks,
and keep gold-path experience separate from evaluation data.
