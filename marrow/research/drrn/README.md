# Isolated DRRN runtime

The image's default command is a metadata-only environment preflight. The
image pins the reference's core Python dependencies, the ScienceWorld 1.2.3
release used by MARROW, a Python 3.8.20 base image, and a Java 17 runtime.
It does not vendor DRRN source or train a model. The explicit smoke scripts
below start only bounded training-split episodes. The registered pilot uses
development outcomes once after training; the official test split remains
unopened.

Build and run the metadata-only check from the repository root:

```sh
docker build --tag marrow-drrn-preflight marrow/research/drrn
docker run --rm --network=none marrow-drrn-preflight \
  python runtime_preflight.py
```

`requirements.in` records direct requirements; `requirements.lock` is the
Python 3.8 x86-64 transitive hash lock. PyTorch uses the CPU-only 1.8.1 wheel.
The image digests pin the Python and Java base images. Re-resolve the lock only
after a reviewed change to those inputs.

`drrn_compat.py` adapts the constructor and lifecycle surface required by the
pinned source and provides RNG/protocol validation helpers.
`compatibility.patch` wires in the adapter, checks task name/index agreement,
seeds the main and worker RNGs, selects training variations using seeded
Python sampling, evaluates the complete fixed development split once at the
final training step, corrects the logged evaluation mean, and writes validated
per-variation scores and predeclared summary metrics to
`development_scores.json`. It records the environment done signal and whether
the episode reached the step cap; the API does not distinguish task completion
from step-limit termination. The evaluation loop enforces the declared
100-step maximum. ScienceWorld 1.2.3 terminates when `moves > envStepLimit`;
the adapter passes the requested cap minus one so the declared
limit is the actual maximum action count. A train-only simulator check
confirmed the two-action boundary. Scores are validated over ScienceWorld's
`[-100, 100]` range. The patch applies to the pinned source commit and its
Python files pass syntax checks. Helper tests cover seed repeatability, split
validation, task mapping, result metrics, and invalid records. Mocked source
tests cover task mapping and variation selection without running episodes.
Metadata preflight validates the checked-in evaluation list against the
installed split.

To prepare a clean checkout, pin it to
`4ed890969f51d580985c83ca8ac22de4443a8343`, run
`git apply --check compatibility.patch`, apply the patch, and copy
`drrn_compat.py` into that checkout's `drrn/` directory. Supply both
`--task_idx=28` and
`--task_name=test-conductivity-of-unknown-substances`; the guard fails before
loading a task if the pinned runtime's mapping differs.

Pass `--eval_set=dev`, `--eval_variations_file=/opt/drrn/evaluation_variations.json`,
and make `--eval_freq` equal `--max_steps`. This binds evaluation to the full
ordered 150-variation development split (300–449) and prevents repeated
development feedback during training. Set `PYTHONHASHSEED` in the process
environment to the same integer as `--seed` before launching Python; the
patched trainer rejects a mismatch. `--seed` initializes Python, NumPy,
PyTorch, replay sampling, and worker-specific streams. This is a reproducible
seed protocol, not a guarantee of bitwise identity across hardware, runtime
versions, or Java-side behavior.

`pilot_protocol.json` freezes the authorized single-seed exploratory run before
training: 8 workers × 10,000 steps (80,000 total), seed `20261202`, and one
final greedy evaluation over all 150 development variations. Its primary
outcome is the fraction scoring exactly 100; it also records mean/per-variation
scores, environment done signals, and episodes reaching the 100-step cap. The
protocol sets Docker limits to 8 CPUs, 5 GiB RAM plus at most 2 GiB swap, and a
12-hour wall-time limit. It forbids test-split access, checkpoint selection,
automatic retries, and capability claims. A single short run is not a
reproduction or evidence of generalization.

The paper reports 8 workers × 100,000 steps, 5 seeds, and test-set evaluations
during training; its Appendix C reports a 100,000-entry replay memory and
priority fraction 0.50. At the pinned source commit, `DRRN_Agent.observe`
inserts every transition with `push(False, ...)`; the prioritized buffer stays
empty, so a 0.50 fraction yields only half-sized sampled batches. The pilot
therefore uses the source default `priority_fraction=0.0`, preserving full
batch updates rather than inventing a priority-labeling rule. This is a
declared algorithm/configuration deviation, in addition to the shorter
single-seed budget and development-only evaluation.

The bounded single-process integration check is preregistered in
`environment_smoke.py`: use two independent simulator instances, seed
20261202, the selected task/index, training variation 0 only, one valid
action per instance, and a step cap of two. Assert reset/step response
structure and process cleanup; emit only structural metadata, not
observations, actions, rewards, scores, or episode results.

`worker_smoke.py` separately preregisters a two-worker `VecEnv` check with the
same seed/task, train-split sampling only, one legal action per worker, and
the same step cap. It asserts response counts and clean shutdown; worker
stdout is suppressed so no action or score text is emitted. Neither smoke
trains a policy or measures task performance. Test variations remain unopened.

`agent_smoke.py` additionally runs one greedy action from a freshly initialized
DRRN using the tokenizer bundled with the pinned source. It uses only training
variation 0, verifies that the selected index is in the legal-action set, and
performs no replay update or model save. This tests tokenizer/model/action
plumbing only; an untrained network is not a baseline or a policy result.

The pinned source tree has an MIT `LICENSE` and includes the SentencePiece
tokenizer artifacts (`unigram_8k.model` SHA-256
`e39bafc94f33c1c5eec072ee713f2e612c22fa4421c64fe7fcfc2c5f39dc0f7e`;
vocabulary SHA-256
`4adefe49aa5cd658377951a9f5912989734162534ab707cf900dacf54bc67f4e`).
It does not include trained DRRN checkpoint weights; the smoke therefore
uses random initialization. The README's example is 8 environments × 10k
steps and estimates 1–2 hours, while the paper reports 100k steps per worker.
The paper's compute table reports 12 hours for DRRN on a 4 GB GPU; that is not
a runtime estimate for this CPU-only pilot.

The three bounded smokes have passed in the isolated image: two independent
simulator instances reset and took one train-only action each; two `VecEnv`
workers reset, took one train-only action each, and shut down; the untrained
DRRN/tokenizer selected one legal action on train variation 0. No reward or
score was reported, no model was updated or saved, and no development or test
episode was run during those smokes. The expanded compatibility suite now
passes 12 tests, and the four patched-source tests and trainer import check
pass in the pinned container. The pilot protocol is frozen and the training
run began under v1, but Docker recorded an OOM event at the 5 GiB memory limit
after 1,107 seconds (exit 137). The last buffered marker was entry into step
64; completion of that step is not established. No checkpoint, development
evaluation, or test-split access occurred. `pilot_protocol_v2.json` records a
manual restart from initialization with the same seed and all scientific
settings unchanged; only the memory cap increases to 7 GiB (9 GiB including
swap). V2 reached 131 buffered step-entry markers in 1,306 seconds and was
intentionally stopped, without a checkpoint or evaluation, after the user
authorized a longer budget. `pilot_protocol_v3.json` records the authorized
36-hour wall-time limit; no scientific settings or container CPU/memory caps
change. V3 reached step-entry marker 1,496 after 11,666 training-runtime
seconds, then was stopped at the user's request to shorten the pilot; no
checkpoint or evaluation was produced. `pilot_protocol_v4.json` freezes a
smaller 1,000-step-per-worker run with the same seed, code, hyperparameters,
and one final full development evaluation. It restarts from initialization;
all partial states are discarded. V4 training is now active, with final
development evaluation pending. These checks verify plumbing and output
validation only, not a trained baseline, task competence, long-duration
stability, or performance.
