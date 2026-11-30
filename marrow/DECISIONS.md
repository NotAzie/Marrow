# DECISIONS

One line each: the choice, the alternative rejected, and why. Append-only.

## Process

- Contract first, body second — rejected: code first and document after, because the tests encode the contract and would drift from it within a day.
- Assertions are never weakened to make a body pass; the contract changes instead — rejected: bending the test, which would have made every later test untrustworthy.
- Stdlib `unittest` — rejected: pytest, because the MANIFEST dep rule is stdlib plus `pypdf` and a test runner is not worth an exception.
- Tests that drive the tick reload `marrow.body.watchdog` in `setUp` — rejected: a process-global stop record and hope, because a tripped watchdog in one test refused the next test's first tick.

## Runtime state

- Durable state under `$MARROW_DATA` (default `marrow/data/`), sandbox under `$MARROW_SANDBOX` (default `marrow/workspace/`) — rejected: state beside the source tree with no override, because tests would write into the repository.
- A checkpoint snapshots **both** roots — rejected: snapshotting the data root only, because an executor write inside the sandbox would survive its own rollback.
- Checkpoints are content-addressed blobs plus a manifest, capped at `MAX_CHECKPOINTS` 20 with a blob sweep — rejected: one flat JSON per snapshot, which cost a full copy of both roots per mutation (measured 220 KiB at tick 30 for 20 snapshots).
- Eviction deletes the oldest manifest and sweeps unreferenced blobs; an evicted id raises `KeyError` — rejected: silently keeping a partial history, because a rollback that cannot reach back must say so.
- `rollback.undo` consumes its checkpoint, so a second undo is `KeyError` — rejected: keeping it, because a consumed checkpoint invites a rollback to a world that has already moved on.
- `exec` does **not** roll back a failed step; it reports `ok=False` and the checkpoint id — rejected: auto-rollback inside `exec`, because `core/tick.py` owns `commit_or_rollback` and must run it exactly once.
- The tick decays drives by a fixed `TICK_DECAY_SECONDS` per tick — rejected: decaying by measured elapsed time, which made the successor state depend on machine speed and broke "same seed + state = same tick".
- Tick failure undoes its own checkpoints newest-first and re-raises — rejected: returning a partially applied state.

## Organism behaviour

- Budget exhaustion raises `RuntimeError` rather than a public `BudgetExhausted` — rejected: a new public exception class, because `test_no_extra_public_callables` forbids extra public callables and the contract was amended first.
- The watchdog owns the stop record; refusing a stopped tick lives in `core/tick.py`, which reads `watchdog._stop` before arming — rejected: a "is stopped" query on the watchdog, whose pinned two-function signature has no room for it, and rejected: `arm()` refusing while armed, which made the second successful tick impossible.
- Effect vocabulary is shared: `file read`, `file created`, `file appended`, `directory ensured`, with paths in `args` — rejected: prose effects, because `plan` predicts effects and `exec` reports them, and a guard test compares them.
- `goals.generate` stamps `last_progress = state.tick` on every candidate — rejected: leaving it out, which broke `drives.demote_stalled` and `comms/report.py` on any real tick queue.
- `self/model.py` keeps a durable store and the tick mirrors the dict it returns into `State.self_model` — rejected: an in-memory global, because a fresh process would forget what it believes about itself.
- `self/journal.py` and `self/narrative.py` append to JSONL and enforce their invariants at the door (one entry per wake cycle; first-person text) — rejected: rewriting third-person text into first person, because history must never be edited.
- `self/docs.py` is a deterministic projection of state plus the narration store; "reproducible from state alone" was amended to say so — rejected: claiming purity it does not have, and rejected: dropping narration from the document.
- `comms/report.py` reports what the state records as recent instead of diffing against the last digest — rejected: storing the last digest, which would break its read-only invariant.
- `main.py` resumes the tick numbering from the episodic log but not the drive/queue state — rejected: claiming persistence it does not have, and rejected: restarting at tick 0, which collided with its own journal.
- `main.py` writes one journal entry and one narrative line per wake — rejected: leaving that to the user, because "one entry per wake cycle" needs a place where a cycle ends.
- `soak.py` sits at the repository root, outside the package — rejected: `marrow/soak.py`, because conformance demands a contract for every module in the tree and the harness is not an organism module.
- `senses/papers.py` accepts bare arXiv ids only, fixed hosts, a 3 s in-process rate limiter that refuses locally — rejected: accepting URLs and relying on the remote server to refuse, because a refusal must not need a request.
- `pypdf` lives in a project venv (`.venv/`) because system Python is PEP 668 — rejected: `--break-system-packages`, which would edit the host interpreter.
- `main.py` saves the complete committed `State` as `$MARROW_DATA/state.json` after every successful tick, with atomic replacement — rejected: rebuilding only the tick number from episodic history, because drives, goal queue, self-model and seed are organism state and must survive process restarts.
- A persisted seed is used when `--seed` is omitted; an explicit mismatching `--seed` is rejected — rejected: silently mixing histories from different random streams in one durable data root.
- If durable state replacement fails, `main.py` consumes the current tick's checkpoints newest-first and returns failure — rejected: leaving the episode and sandbox artifact committed without the successor state that describes them.
- Lifecycle and tick transitions catch `BaseException` only to roll back their checkpoint(s), then immediately re-raise; an interrupted individual executor step consumes its own checkpoint — rejected: rolling back only ordinary exceptions, because Ctrl-C during a partially completed action must not leave files, budget loss, or orphan checkpoints behind.
- The entry point also catches `BaseException` around successor-state persistence and wake recording, rolls back transition and action checkpoints, then re-raises interruptions — rejected: treating Ctrl-C as failure to commit but leaving its already logged actions in the durable world.
- The tick scheduler stores its last selected goal in the self-model and resumes the ranked queue immediately after that cursor — rejected: recalculating the same static top-score first every tick, which starved lower-ranked goals.
- The third consecutive selection of one goal with no alternative produces a checkpointed, verified no-action tick and trips `repeated_action` before another mutation — rejected: either silently repeating forever or truncating the fixed nine-stage tick before verification and logging.
- A tick with no mutating step takes a checkpoint specifically for its episodic/self-model log — rejected: leaving autonomous rest-like or no-goal observations outside the rollback boundary.
- Budget overspend trips the watchdog after storing zero and before raising — rejected: an exception that reports exhaustion while leaving the organism free to continue acting.
- Action competence is measured as cumulative correctness of predicted versus observed operation effects, and learning progress is the per-outcome change in that accuracy — rejected: raw surprise, action count, or self-reported success as a proxy for learning.
- Curiosity rises by `0.1 * (1 - clamp(mean learning_progress, 0, 1))` after fixed decay — rejected: decaying curiosity toward zero even when measured learning is stalled.
- Writes report `created`, `updated`, or `unchanged` from byte comparison, and dry-run predicts from current confined bytes — rejected: calling every write “created,” which would let repeated overwrite actions fake novelty or competence.
- Rest researches one least-attempted fixed topic when curiosity reaches 0.7; it reads an unseen arXiv source, checks extracted claims against beliefs, and records only sourced non-conflicting claims — rejected: surprising or noisy observations as curiosity targets, and rejected: storing paper text as fact without source and conflict checks.
- PDF claim extraction requires explicit sentence-ending punctuation — rejected: treating every line break as a claim boundary, because PDF layout headers and author lists then became beliefs.
- Research persistence adds a conservative uppercase, period, recognized-predicate filter — rejected: storing every punctuated PDF fragment, because column and line breaks can leave grammatical-looking tails that are not claims.
- Only the abstract before the Introduction is eligible for memory — rejected: taking the first five sentences from the whole PDF, because body text and layout fragments can dominate the claim list.
- Fixed arXiv topics use quoted exact phrases — rejected: loose all-fields multiword matching, because recent unrelated papers sharing one generic term were selected first.
- Remember every source id that was attempted, including failed PDF fetches — rejected: remembering successful reads only, which made oversized or persistently unavailable results recur forever.
- Tick planning passes a temporary current-tick goal to `demote_stalled` and rotates only the fresh prefix, or the full queue when none are fresh — rejected: sorting away the demotion or freezing an all-stalled queue, which silently ignored the stalled-goal rule or starved other goals.
- Paper exploration resumes a page offset per exact topic and advances by arXiv's page size after exhausting it — rejected: re-querying only the newest ten results, which made a long-lived reader stall permanently after ten papers.
- Attempted arXiv ids are retained in the durable self-model as well as episodic history — rejected: relying on a bounded tail, which eventually forgets old failed and successful source ids during a continuous run.

## Research basis — 2026-11-28

- Curiosity should follow competence or compression progress rather than raw novelty — the Oudeyer/Kaplan typology warns that novelty, surprise, and learning progress are distinct operational drives, so surprise alone is rejected ([2007 typology](https://pmc.ncbi.nlm.nih.gov/articles/PMC2533589/), [Schmidhuber's compression-progress formulation](https://arxiv.org/abs/0812.4360)).
- Intrinsic rewards should depend on action-controllable outcomes — Pathak et al. use a learned feature space that ignores observations the agent cannot affect, which addresses noisy-TV attraction better than pixel surprise ([ICML 2017](https://proceedings.mlr.press/v70/pathak17a.html)).
- Rest must replay experience and preserve older knowledge — sleep-like replay improved retention across sequential tasks in the tested neural systems; simply discarding old episodes is rejected ([Nature Communications 2022](https://www.nature.com/articles/s41467-022-34938-7)).
- Open-endedness cannot be proved by one fixed scalar — mechanisms and system-specific analysis matter because an open-ended process may leave the measure's model behind ([Artificial Life 2024](https://doi.org/10.1162/artl_a_00399)).
- Reflection must feed future action — Reflexion stores verbal feedback in episodic memory to alter later attempts; a narrative that only describes the past is not enough ([NeurIPS 2023](https://proceedings.neurips.cc/paper/2023/file/1b44b878bb782e6954cd888628510e90-Paper-Conference.pdf)).
- Action selection can include information gain as well as homeostatic preference — active-inference formulations evaluate expected future outcomes, not just immediate reward; Marrow's current fixed planner does not yet implement that model ([Parr and Friston 2019](https://discovery.ucl.ac.uk/10082773/1/Parr-Friston2019_Article_GeneralisedFreeEnergyAndActive.pdf)).

## Hardening — 2026-11-28

- Cognitive capability claims are recorded in an evidence-linked scorecard with explicit limits; consciousness-related claims remain Unknown — rejected declaring internal experience from first-person language or successful behavior because neither establishes subjective experience.
- Drive-linked action bias is classified as emerging functional affect, while subjective emotion remains Unknown — rejected both reducing affect to its label and claiming felt emotion from control-state dynamics alone.
- The first world model is an exact-support, one-step empirical filesystem transition model stored in episodic tick records — rejected learned generalization and multi-step simulation because no transition data currently supports them; unknown remains unknown.
- Task-specific file verification re-reads the artifact through the sandbox and compares it with an explicit acceptance string — rejected trusting executor status or artifact shape because neither proves the produced bytes meet a task criterion; the verifier cannot judge whether the criterion itself is meaningful.
- Checkpointed paper research passes a fixed source/disposition predicate before its outcome is reported as verified — rejected treating a successful fetch or `status=read` as task completion, because neither proves a claim was retained with provenance or explicitly checked against cited counterevidence; truth remains unverified.
- The verifier receives detached semantic fact and contradiction snapshots in criteria, with lifecycle performing the I/O — rejected verifier-side storage reads, because they would violate the artifact-plus-criteria boundary and make its verdict depend on hidden mutable state.
- The `split_file` tick action gets an operation-specific acceptance criterion over pre-action source text and independently reread output files — rejected trusting executor status or its predicted trace, because those cannot detect corrupted, missing, reordered, or extra output parts.
- The `run_test` verifier re-executes its detached `exists`/`contains`/`equal_files` checks over current sandbox state, and the artifact omits plan steps — rejected trusting the executor's pass bit or passing the shared plan object, because post-action changes could otherwise commit and the verifier would share planner-mutated state.
- File-content verification applies only to the final file-producing action and checks exact post-action bytes, including pre-action bytes for append — rejected checking every intermediate write, because a later intended action may update or delete that intermediate file.
- Delete, move, and mkdir each receive post-action filesystem predicates; move must preserve pre-action source bytes — rejected trusting executor status labels, because the actual final paths or contents may have changed before commit.
- Final read/list/grep/diff actions are independently re-executed against the sandbox before commit — rejected trusting an observation captured earlier in the tick, because the world may change before the plan is accepted.
- Extracted claim spans must resolve to unchanged local PDF/text source bytes — rejected treating lexical extraction as evidence of truth or relying only on extractor-reported spans, because those fields must remain grounded in the document actually read.
- Sample only among feasible operations at the minimum recorded attempt count, with seeded tie-breaking and review preference within ties — rejected uniform action sampling, because it ignored durable experience and could repeatedly select well-explored verbs while leaving others untouched.
- Keep operation-effect prediction accuracy separate from independently verified task-success accuracy; only the latter drives learning progress, goal ranking, and curiosity homeostasis — rejected treating predicted/observed label agreement as competence, because an accurately predicted but useless artifact is not task success.
- A first verified task outcome is recorded but does not by itself regulate curiosity; require at least two measured attempts before treating the per-operation delta as a learning rate — rejected using the undefined zero-history baseline as sustained progress, because one initial success is not evidence of a rate of improvement.
- Seeded action selection uses verified task-success estimates within a two-attempt exploration band — rejected strict least-attempt-only selection, because its behavior never changed when verified outcomes differed; bounded exposure still prevents action starvation.

- The sandbox exposes the complete required action vocabulary through one checkpointed executor and a fixed internal shell command set — rejected arbitrary subprocess execution because shell text can escape the path-confined interface.
- Goal selection uses measured signed success-rate change times reversibility over cost, deficit tie-break, and an eight-tick novelty deadline — rejected round-robin because it ignores learning yield.
- Network search and retrieval run in lifecycle rest, while per-tick action sampling is seeded and local — rejected live network calls inside `run_tick` because remote responses break seeded trace replay and can exceed the tick watchdog.
- A failed optional action rolls back at its own checkpoint and is logged while the verified core artifact remains committable — rejected whole-tick rollback for unreachable sources because one optional exploration failure should not erase verified local work.
- Goal assertions reuse a stored semantic fact with its exact source id and confidence — rejected generated claims with placeholder source ids because provenance must support the asserted text.
- Goal notes rotate in eight-tick path cycles — rejected one new directory per tick because checkpoint scans grew with the entire run; the cycle length also caps repeated path pairs at the novelty bound.
- Rest selection is forced at energy deficit 0.75, and full budget recovery remains in lifecycle rest — rejected always-available rest because it starved other verbs, and rejected budget reset inside each action because it prevented real lifecycle rest and research.
- Accelerated time scales time-driven decay and curiosity homeostasis; energy remains tied to work cycles and safety retains a 0.55 deficit floor — rejected accelerating passive decay alone because all goals disappeared and the organism stopped learning.
- Goal records preserve the lifetime maximum of measured success-rate progress when a completed goal is activated again — rejected clearing the peak because recurring drives erased real prior learning evidence from the active goal ledger.
- Memory review action weight grows with recorded experience and remains seeded; its input is the exact claim from the latest tick episode — rejected raw surprise and generated statements because they do not audit remembered evidence.
- Each plan cites one seeded id from the latest 200 episodic records in its note and outcomes — rejected creating a separate artifact per memory because it grew storage without adding a new action.
- Goal note paths wrap over eight cycle slots — rejected monotonically increasing cycle ids because they created an unbounded workspace over long runs.
- Checkpoint blob retention uses a per-root reference index, rebuilding on root change and adjusting on save/eviction — rejected rescanning all manifests and blobs after every save because it made long seeded runs needlessly slow.
- Goal note paths refine from one new cycle slot per eight ticks to one per tick as recorded observations grow, and wrap at 64 slots — rejected counting episode-reference ids as subject variety because they are memory links, not action targets; bounded slots keep mature work from creating an unbounded path tree.
- P0–P15 work is sequenced by audited capability dependencies, beginning with external task acceptance and a consequential but confined environment — rejected optimizing individual capability labels in isolation because that would not resolve the shared grounding and evaluation failures.
- External task envelopes carry submitter-authored actions and detached acceptance predicates through a bounded FIFO in checkpointed data — rejected inferring success criteria from the planner because that would let the system certify its own work; the evaluator still cannot establish objective value or sender authenticity.
- World captures include semantic fingerprints and budget only for operations that observe or change those domains, with unchanged semantic files served from a metadata-validated cache — rejected rescanning every store for every action because it exceeded the fixed tick timeout; exact-support state remains explicit.
