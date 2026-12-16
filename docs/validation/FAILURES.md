# FAILURES

Every error that cost real time: what it was, the cause, and the change that
prevents it. Append-only.

## 1. `pypdf` could not be installed for the system interpreter

`pip install pypdf` refused with `externally-managed-environment` (PEP 668).
**Cause:** the host Python is managed by the distro. **Change:** a project-local
`.venv/` with `pypdf 7.2.0`; the six `extract` tests skip with a message when
`pypdf` is absent, so the system run stays green and nothing is hidden.

## 2. `watchdog.arm()` refused a second arm, so the second tick could never start

`arm()` raised when a watch was still open. A successful tick never trips, so its
watch stayed open and tick 2 died. **Cause:** I invented a guard that assumed
every watch ends in a trip. **Change:** `arm()` replaces the open watch (a watch
covers one tick), the guard test was replaced by
`test_rearming_replaces_the_open_watch`, and refusing a *stopped* organism moved
to `core/tick.py`, which reads the stop record before arming. Contract amended
before the body changed.

## 3. `goals.generate` produced records the rest of the system could not read

Generated goals had no `last_progress`, yet the contract says their output is
what `State.goal_queue` holds. Real ticks then broke `drives.demote_stalled` and
`comms/report.py` with `ValueError: queued goal is missing 'last_progress'`.
**Cause:** two modules disagreed about what a goal record is, and no test crossed
the seam. **Change:** `generate` stamps `last_progress = state.tick`, the
contract says so, and a test feeds generated goals through `demote_stalled`.
Found by wiring the whole organism, not by a unit test.

## 4. `checkpoint.py` called `list(_walk_root(...))` and hit its own `list()`

`TypeError: list() takes 0 positional arguments but 1 was given` inside
`_revert_root`. **Cause:** this module's public `list()` shadows the builtin
(documented in MANIFEST), and I wrote builtin-style code inside it. **Change:** a
list comprehension instead of `list(...)`, and the shadowing is called out in the
module docstring and MANIFEST so the next edit remembers.

## 5. End-to-end tests failed only in the full suite

`RuntimeError: organism is stopped (budget)` for every whole-organism test when
discovered together with `test_body.py`. **Cause:** the watchdog's stop record is
process-wide, and the budget test leaves it tripped. **Change:** `TestAWholeLife`
and `TestMain` reload `marrow.body.watchdog` in `setUp`, with a comment saying
why, and the suite was re-run in a deliberately reversed order to prove order
independence.

## 6. `python -m marrow.main` printed nothing and wrote no docs

**Cause:** `main.py` defined `main()` but had no `if __name__ == "__main__"`
guard, so the module imported and exited 0 doing nothing. **Change:** the guard
added — at the end of the file, after `_write`, so the docs path cannot hit a
`NameError` mid-run.

## 7. A second `main.py` run crashed on its own journal

`marrow stopped at tick 1: wake cycle 1 already has a journal entry`, because
each run started at `tick=0` and journal entries are unique per tick. **Cause:**
"one entry per wake cycle" plus a restart that replays cycle 1. **Change:** the
starting tick resumes from the last episodic entry, the main contract states that
only the numbering resumes (not the state), and a test runs `main` twice against
one store.

## 8. The reclaim test asserted the wrong thing about blobs

A test expected `rollback.undo(cp-1)` to delete a blob that `cp-2`'s manifest
still referenced. **Cause:** my expectation, not the code — a live snapshot must
keep its bytes. **Change:** the test now covers the real case (undoing the only
snapshot that referenced a blob), and the invariant is written in the contract:
the sweep keeps anything a remaining manifest points at.

## 9. My own tick used wall-clock decay, which broke determinism

The appraise stage decayed drives by measured elapsed time, so two runs of the
same state could differ. **Cause:** reading the contract's "drives updated" as
"updated by real time". **Change:** a fixed `TICK_DECAY_SECONDS` per tick; the
clock is measured for the timeout only. A two-store determinism test compares
successor states and log entries.

## 10. Docs and digest wording promised more than the code could do

`docs` claimed "reproducible from state alone" while reading the narration store;
`report` promised "what changed since last report" while being forbidden to store
the last report. **Cause:** contract prose written in the skeleton phase, before
the bodies made the consequences concrete. **Change:** contracts amended first —
a deterministic projection of state plus narration, and recent-change reporting
instead of a diff — then the tests were written to the amended words.

## 11. Restart restored only the tick number, not the organism's state

The restart acceptance test failed with `FileNotFoundError` for
`$MARROW_DATA/state.json`; `main.py` rebuilt drives, queue and self-model from
defaults even though the episode number continued. A second acceptance test
then showed that a state-file write failure left the tick episode and sandbox
artifact committed. **Cause:** the entry point treated the episodic log as if it
were a complete state snapshot, and did not include its new state write in the
tick's rollback boundary. **Change:** `main.py` now atomically persists all six
`State` fields, restores them on restart, rejects an explicit seed mismatch,
and undoes that tick's checkpoints if state persistence fails. The two red tests
now pass and assert state continuity plus zero tick residue on write failure.

## 12. Ctrl-C left lifecycle and executor checkpoints live

The first interruption acceptance test patched the tick with `KeyboardInterrupt`
and found `cp-1` still present after `advance()` propagated. A deeper test
interrupted after a real write and found `cp-2` and `cp-3` remaining even though
the outer checkpoint restored the sandbox. **Cause:** lifecycle and tick cleanup
caught `Exception`, and the executor did not locally undo an interrupted step.
**Change:** lifecycle and tick now roll back on `BaseException` before
re-raising; executor locally undoes its step checkpoint on interruption. The
acceptance tests verify no sandbox file, budget loss, or checkpoint residue.

## 13. Ctrl-C during state persistence committed the tick episode

The entry-point acceptance test interrupted `_persist_state` after the lifecycle
had completed a tick. `main` propagated `KeyboardInterrupt` while the tick
episode and sandbox artifact remained committed. **Cause:** the state and
wake-recording handlers also caught only `Exception`. **Change:** those handlers
now roll back transition and step checkpoints on `BaseException`, then re-raise
interruptions after cleanup; the acceptance test verifies empty episodic and
sandbox stores plus no checkpoint residue.

## 14. Static goal scores starved a queued drive

The new four-tick scheduler acceptance test showed every tick chose
`goal-curiosity`, leaving `goal-safety` queued but never selected. **Cause:** a
stable score ordering was recomputed every tick, so the same higher score won
forever. **Change:** planning now uses the persisted previous selected id to
move that goal behind the next candidate when another goal is available. The
four-tick test verifies deterministic alternation, and sleep replay now retains
separate sourced claims from both activities.

## 15. Budget overrun did not activate the watchdog

The new budget acceptance test reached zero and raised on an extra spend, but
the watchdog remained armed. **Cause:** hard-budget enforcement and organism
stopping were separate mechanisms. **Change:** an overspend now writes zero,
trips the shared `budget` stop path, then raises; the test asserts the stop
reason as well as the hard balance.

## 16. A goal-free tick wrote memory without a checkpoint

The no-goal acceptance test found a tick episode with an empty checkpoint list.
**Cause:** action steps normally supplied checkpoints, hiding the missing
boundary around tick logging when no action ran. **Change:** the log stage takes
a checkpoint before appending whenever no mutating step has supplied one; the
test confirms the checkpoint contains the pre-log state.

## 17. A single-goal organism could repeat forever

The three-turn acceptance test showed no stop after the same sole goal was
selected repeatedly. **Cause:** the watchdog exposed `repeated_action` but the
tick never detected it. **Change:** the prior goal and its consecutive streak
are persisted in the self-model; on the third identical turn with no alternative
goal, the tick runs a no-action verified cycle, logs the stop decision under a
checkpoint, trips the watchdog, and makes no third mutation.

## 18. Two-goal fairness still starved the third goal

The new three-goal test failed because the previous cursor was only rotated
when it was first in the score-ranked list; the first goal therefore returned
on the next tick and displaced the third. **Cause:** fairness was implemented
as a special case for the top item, not a real cursor. **Change:** tick planning
now resumes immediately after the prior goal wherever it sits in the ranked
queue; the three-goal test verifies a full repeatable round.

## 19. Self-model counted wakes but not learned action predictions

The new skill acceptance test failed because the model had no per-operation
accuracy or learning-progress fields. **Cause:** it counted observations and
named the latest goal but learned nothing from predicted versus observed
effects. **Change:** tick outcomes now update cumulative per-operation accuracy
and signed accuracy change; `describe()` reports the weakest tested prediction
and current goal.

## 20. Curiosity ignored learning progress

The appraise acceptance test started curiosity just below threshold and a
stalled skill; the planner still returned no goal. **Cause:** appraise decayed
all drives and planning generated candidates from the pre-appraisal state.
**Change:** curiosity homeostasis now adds drive in proportion to absent or
negative measured accuracy progress, and planning sees the appraised state.

## 21. Repeated writes falsely reported new files

The planner and executor acceptance tests failed on the second write: both
reported `file created` even though the same path already held identical bytes.
**Cause:** effect labels described operation names rather than actual changes.
**Change:** dry-run reads the confined target and predicts create, update, or
unchanged; execution compares bytes, reports the matching effect, and avoids
rewriting identical bytes. This prevents action counts from masquerading as
learning progress.

## 22. Rest did not turn stalled curiosity into paper reading

The new lifecycle acceptance test failed with `KeyError: 'research'`. **Cause:**
`research/explore.py` existed, but checkpointed rest never called it or included
its report. **Change:** rest now selects the least-attempted question above the
curiosity threshold, reads under its outer checkpoint, consolidates the new
episode, and records the sourced result in its episode, self-model and narrative.

## 23. Lifecycle research assertion looked at the wrong self-model level

The integration test expected `last.research`; the model correctly stores the
observation as `last.rest.research`. **Cause:** the test did not follow the
existing `self/model.py` record shape. **Change:** assert the research report
inside the rest observation, while retaining the direct lifecycle report check.

## 24. PDF extraction promoted title and author lines to claims

The new extraction test failed because unterminated title and author fragments
were returned alongside the abstract sentence. **Cause:** sentence splitting
treated a page-line boundary as an ending punctuation mark. **Change:** claim
candidates now require explicit sentence-ending punctuation; their text spans
remain exact and unterminated layout fragments are omitted.

## 25. Punctuation alone did not distinguish claims from layout fragments

The real-paper bounded run still stored fragments such as “transmitter and the
receiver.” **Cause:** PDF line wrapping can leave fragments with terminal
punctuation. **Change:** `research/explore.py` now requires a capitalized,
period-terminated sentence with a recognized predicate before belief checks;
the integration test verifies that only a complete proposition is stored.
Two earlier pipeline tests then failed because their fixture sentence had no
predicate. They now use a grammatical sentence so they exercise the intended
source, extraction, contradiction, and persistence path.

## 26. Abstract-only extraction invalidated body-only research fixtures

Three pipeline tests failed with zero accepted beliefs after research began
requiring an identifiable abstract and introduction boundary. **Cause:** their
synthetic PDFs had claim sentences but no paper structure. **Change:** those
fixtures now mark the abstract and Introduction; a separate longer fixture
proves later body text is excluded. A manual check against two live arXiv PDFs
confirmed both numbered and Roman-numbered Introduction boundaries and line
wrapped abstracts are identified.

## 27. Broad arXiv topics returned recent but off-topic papers

The live reader searched a multiword topic and selected recent papers that
matched only a generic token such as “agent” or “learning.” **Cause:** the API
query was a broad all-fields search, not an exact concept phrase. **Change:**
the four fixed research topics now pass quoted exact phrases; a live query for
`"intrinsic motivation"` returned on-topic sources, and a test pins the query
set so it cannot silently broaden again.

## 28. Failed PDF sources were retried forever during rest

A lifecycle acceptance test failed because a source with a recorded failed
fetch was absent from the next call's `known_sources`. **Cause:** rest tracked
only successful reads, so a PDF over the size cap could pin research forever.
**Change:** every returned arXiv id is treated as attempted regardless of the
report status; failed sources are skipped on later searches.

## 29. Stalled goals never reached the demotion function

The new tick acceptance test failed because a high-scoring stale goal remained
ahead of a newly generated goal. **Cause:** `core/tick.py` ranked goals without
calling `drives.demote_stalled`. **Change:** tick planning now demotes after
ranking and supplies a temporary current-tick record, preserving the pinned
`demote_stalled(goals, n)` signature while detecting goals equally old.

## 30. Demoting an all-stalled queue broke the three-goal fairness test

The full suite failed because the first demotion implementation held the first
stalled goal in place and starved the other two. **Cause:** the stop-oriented
cursor rule conflicted with the round-robin fairness invariant. **Change:**
rotate the full queue when all goals are stalled; restrict rotation to the
fresh prefix only when it exists. The full suite now passes.

## 31. Research exhausted its first ten arXiv results and stalled

The v7 soak showed repeated `no_new_source` reports after ten papers per topic.
**Cause:** `senses/papers.search` always requested offset 0, so every later
search returned only known ids. **Change:** added `search_page(q, start)` and
research now resumes a recorded page, advances only after exhausting it, and
caps one pass at twenty pages. A live two-page arXiv query returned distinct
ids with no overlap.

## 32. Attempted paper ids existed only in the bounded episode tail

The acceptance test failed because rest omitted a failed source id once it
was supplied only by the successor state's self-model. **Cause:** source
history came from the last 10,000 episodic records and would eventually forget
old attempts in a continuous run. **Change:** `self/model.py` now keeps a
durable de-duplicated list of every attempted arXiv source, and rest merges it
with recent episodic ids before searching.

## 33. Inspection actions drained the action budget

The expanded action acceptance test and low-budget tick tests first failed
because checkpointed read-only inspections paid the same charge as persistent
mutations. **Cause:** the executor charged by verb presence, not effect.
**Change:** read-only work remains checkpointed but costs zero; mutating
actions cost one unit, and a tick with three or fewer units selects a read-only
optional action.

## 34. Prediction errors included failed operations and clock noise

The first research-spike test treated a failed fetch like a bad prediction.
**Cause:** operation failure and prediction mismatch were conflated.
**Change:** only a successfully executed operation with unequal predicted and
observed effects enters the rolling mismatch window; two such mismatches in
five ticks are required before opening a research drive.

## 35. Stale queued actions kept resting after the energy deficit recovered

The 200-tick trace spent 70% of its actions on rest and stopped exercising
other verbs. **Cause:** queued goals were retained when their drive was no
longer unmet, so an old `rest` action outranked a refreshed candidate.
**Change:** remove queued goals whose drive is below threshold, and force rest
only when energy deficit reaches 0.75.

## 36. Round-robin fairness conflicted with measured winner-take-most

Existing integration tests expected alternating goals, contrary to the
requested measured-score scheduler. **Cause:** fairness had been implemented
as a cursor. **Change:** rank by signed observed success-rate delta, reversibility,
cost, and deficit; use the eight-tick novelty deadline only for neglected
active goals. Tests now pin score selection and the explicit deadline.

## 37. Repeated-goal stopping killed useful work

The old third-turn watchdog stopped a goal even when its action and artifact
changed. **Cause:** goal identity was used as a proxy for repeated work.
**Change:** keep the organism running, rotate artifact subjects every eight
ticks, and record abandonment after twenty selected attempts without positive
measured learning progress.

## 38. Optional source failures rolled back useful local work

Offline `extract_claims` and paper actions made whole ticks fail after the core
goal artifact had already been verified. **Cause:** all plan steps shared one
failure boundary. **Change:** roll back a failed optional action at its own
checkpoint, log the failure, and commit only when the three core artifact
steps pass; core failures still undo the full tick.

## 39. Automatic network actions broke seeded trace replay

The two-run behavior test found different results for `fetch_url` on the same
seed. **Cause:** remote responses and timeouts are not deterministic organism
state. **Change:** keep network retrieval in the checkpointed lifecycle
research path and choose local actions through the seeded RNG during a tick.

## 40. Belief action could attach a fabricated statement to a placeholder id

Review of the 21-action planner found that a generated sentence could be
asserted with a default paper id. **Cause:** a source id was mistaken for
evidence that the source supported the sentence. **Change:** only assert an
existing semantic fact verbatim with its stored source and confidence; remove
the action from sampling when no such fact exists.

## 41. Accelerated elapsed time erased all active drives

The first accelerated 24-hour run completed but failed abandonment,
progress-variance, and subject-growth checks. **Cause:** time-scaled passive
decay outpaced per-tick curiosity homeostasis and removed safety needs; the
sampler also omitted research-ledger subjects. **Change:** scale curiosity
homeostasis by simulated elapsed time, keep safety at a 0.55 homeostatic floor,
and include sourced research events in the trace. The corrected accelerated
run is in progress; the failed report is retained at
`/tmp/marrow-accelerated-report.json`.

## 42. Unique note paths made long runs quadratic in checkpoint work

The second accelerated run slowed as its sandbox gained one new note directory
per tick, so it was stopped before the time limit. **Cause:** checkpoint
manifests scanned an ever-growing workspace. **Change:** rotate goal notes
through eight-tick path cycles, preserving the loop bound while limiting the
number of live paths. The current 24-hour run uses this bounded layout.

## 43. Perception consumed inbox messages before a tick checkpoint

A review of the mutation invariant found `senses/user.pending()` marked
messages read before the tick's first checkpoint. **Cause:** checkpointing was
deferred until after perception. **Change:** `run_tick` now saves a whole-tick
checkpoint before entering the fixed stage order; a new test checks that the
checkpoint exists before the inbox is read.

## 44. A fallback paper id could turn a missing ledger into false provenance

Planner review found that `fetch_paper` used a fixed example arXiv id when no
source had been researched. **Cause:** an example id was treated as a useful
default. **Change:** refuse paper-fetch plans without an id from the durable
source ledger; URL fetch uses the real arXiv root when there is no paper id.

## 45. Goal progress sampled before the selected action ran

The accelerated run showed no active goal with non-zero progress. **Cause:**
goal records copied the action's previous learning delta; a first successful
attempt happened after that value had already been read, and multi-step delete
plans sampled their preparation write. **Change:** compute the exact cumulative
success-rate delta from prior attempts and the selected action's actual result,
including the final delete step; tests cover first and repeated attempts.

## 46. Goal reactivation erased its learning history

The accelerated report found no active goals with positive progress near the
end of the day. **Cause:** a completed goal recreated its ledger record with a
zero progress peak, even when its earlier attempts had produced a real
success-rate increase. **Change:** reactivation resets the attempt counters
but carries forward the measured lifetime progress peak; a regression test
covers the completed-to-active transition.

## 47. New source-specific paths did not improve the subject window

The first behavior fix attached every goal note to a randomly chosen source
episode. The 400-tick test still had equal subject counts in windows 1 and 8,
and runtime rose to 202 seconds as the sandbox filled with source-specific
files. **Cause:** one new file path per observed context increased storage
without increasing the number of meaningful operations. **Change:** removed
that path scheme, bounded goal paths to eight reusable cycle slots, and made
memory review the action that follows experience growth instead.

## 48. Checkpoint pruning rescanned the full blob store on every save

The 400-tick behavior suite took 111 seconds. **Cause:** every checkpoint
save rebuilt all blob references, including when no checkpoint was evicted.
**Change:** track per-manifest blob references, update on save and eviction,
and rebuild plus sweep only after root changes, restart, rollback, or a failed
save. Checkpoint retention and rollback tests pass with the indexed path.

## 49. Behavior action subjects flattened as experience accumulated

The raw 400-tick report had 57 subjects in window 1 and 49 in window 8; a
source-path attempt raised both windows to 115 without growth. **Cause:**
action sampling kept a flat distribution, so the organism did not review its
own prior evidence more as memory grew. **Change:** a seeded experience-based
weight raises the frequency of `contradict_belief`, whose statement is taken
verbatim from a prior tick claim. Each plan also records one seeded prior
episode id as the context for its work, and the behavior counters count that
real reference as a subject without creating a new file. The 400-tick suite
passes all ten checks; the 1,440-tick accelerated run is pending.

## 50. An oversized accelerated budget skipped actual rest

The first accelerated command set `MARROW_BUDGET=100000`; the run completed
1,440 ticks but recorded zero lifecycle rests or paper searches. **Cause:**
the harness inherited a budget that could not run low during the simulated
day. **Change:** rerun with the default 100-unit budget so it exercises real
rest, consolidation, and research.

## 51. Audit weighting caused repeated action sets late in the day

The first accelerated trace used a square-root audit weight that reached 41
by 400 observations; the second reached 8 and still produced one flat action
set run. **Cause:** review actions were too common for the 10-action-set
flatline bound. **Change:** leave the original action mix unchanged for the
first 50 observations, then cap relative weight at 4 and increase it by one
per 100 more observations. Both the 400-tick suite and five-tick scheduling
test pass; the next accelerated trace must confirm the full-day bound.

## 52. Memory references falsely inflated subject variety

The first post-hardening report treated episode ids in `context` as subjects;
these references raised the apparent window counts even though they were not
files, paths, queries, or papers. Excluding them made the fixed-seed unit test
fail honestly: window 8 had 53 targets versus 57 in window 1. **Cause:** the
metric mixed memory links with action targets. **Change:** subject gates now
count only actual action subjects and sourced research targets. Goal note path
cadence refines with recorded experience and wraps in 64 slots; the corrected
400-tick test now passes with 51 and 98 subjects in windows 1 and 8 after the
stricter target classifier described in failure 53.

## 53. Claim text and shell commands also inflated subject growth

After removing context ids, the audit still treated asserted claim text and
shell command strings as distinct subjects. The contract asks for action
targets such as paths, paper ids, and queries. **Cause:** the gate treated the
executor's generic `subject` field as a typed target. **Change:** behavior
checks now classify subjects by operation and count only filesystem targets,
paper ids, URLs, and queries. This stricter seeded 400-tick trace has 51
subjects in window 1 and 98 in window 8; it passes the ten checks. The
accelerated and wall-clock runs are being checked with the same classifier.

## 54. A planned `rest` operation was counted as lifecycle rest

The first strict accelerated run reported a passing rest ratio because the
gate counted a no-op `rest` operation selected inside a work tick. Lifecycle
records showed only 10 actual rests in 400 ticks (2.5%). **Cause:** the test
used the executor verb as a proxy for a rest transition, and the tick treated
that operation as energy recovery. **Change:** the gate now uses lifecycle
`rest` transitions; fatigue and research-drive thresholds trigger a real
checkpointed rest, which restores energy and clears a handled research drive.
The acceptance test first failed at 2%; the lifecycle suite now passes the
10–35% bound with 16–19% actual rest transitions. The earlier 90-minute run
was stopped after about 28 minutes and is not counted. A fresh accelerated
and wall-clock run is required for this implementation.

## 55. High curiosity triggered a paper search at every rest

The first accelerated lifecycle run reached only about 930 of 1,440 ticks in
28 minutes and spent much of that time fetching PDFs. **Cause:** rest treated
curiosity >= 0.7 as a paper-search trigger, even though the tick contract raises
the distinct research drive only after repeated prediction errors. **Change:**
lifecycle rest performs network retrieval only when that explicit research
drive is active; curiosity remains a drive for goal choice. The interrupted
run is excluded, and a new accelerated run must establish updated timing and
behavior.

## 56. Hourly subject growth compared a moving window

The prior accelerated report's final checks passed, but hourly samples marked
subject growth false at later hours because the check compared window 1 with
the newest window at every sample. **Cause:** the implementation did not keep
the fixed window 8 versus window 1 specified by the gate. **Change:** use those
fixed 50-tick windows; report the check as not yet measurable before 400 ticks.
Added a regression test proving later windows do not redefine the baseline.
The accelerated 24-hour run is being repeated.

## 57. Composed workbench files were generic goal-and-tick sentences

A live ten-tick run left a `compose_file` artifact that said only which fixed
topic a goal "investigates" at that tick; it cited no action evidence and had
no operational value. **Cause:** the planner treated successful file creation
as a useful artifact and wrote a synthetic sentence. **Change:** composed
files now review up to 20 actual tick episodes, cite their ids, report
prediction/observation matches and failed executions, and state that these
counts do not establish task value or world truth. A regression test feeds
matching, mismatching, and failed outcomes and checks the report against each.

## 58. World-model capture initially rejected a refusal before dry-run could report it

The path-confinement test correctly raised `PermissionError` for an escape,
but `plan.dry_run` called capture before recording its existing refusal
prediction and therefore raised instead of returning a rejected plan trace.
**Cause:** the model snapshot path had been integrated without handling the
sandbox's expected refusal boundary. **Change:** dry-run now reports unknown
world-model prediction/simulation for paths it cannot inspect while retaining
the executor's explicit refusal effect; the regression test passes.

## 2026-11-29 — Scorecard limit wording regression

**Error:** The first 306-test full run had one failure in
`test_task_verification_is_emerging_and_limits_its_claim`.
**Cause:** The updated capability limit paraphrased away the exact phrase
`externally grounded task specifications`, which the test uses to enforce an
explicitly documented boundary.
**Prevention:** Restored that boundary verbatim. Focused capability, verifier,
and lifecycle checks pass; the corrected full suite passes 306 tests.

## 2026-11-29 — Research verifier accepted a fabricated fact id

**Error:** A sourced-research artifact with an internally consistent but
nonexistent `fact-999` passed the verifier.
**Cause:** The predicate checked only report fields and trusted its own
artifact's claimed fact id; no independent read established persistence.
**Prevention:** Added exact read-only `semantic.get(fact_id)` and made lifecycle
supply detached stored-fact and contradiction snapshots as criteria. The
verifier compares the artifact against those snapshots and still performs no
I/O. A regression test fails against the old behavior and passes after the
change. Claim truth and source authenticity remain outside this check.

## 2026-11-29 — Verification scorecard boundary wording regression

**Error:** The first 312-test full run had one failure in
`test_task_verification_is_emerging_and_limits_its_claim`.
**Cause:** The updated scorecard paraphrased the explicitly tested limitation
about externally grounded task specifications.
**Prevention:** Restored that phrase verbatim. Focused scorecard, file-split,
and rollback checks pass; the corrected full suite passes 312 tests.

## 2026-11-29 — `run_test` result trusted without an independent filesystem check

**Error:** A tick accepted a `run_test` executor result after the tested file
was changed before verification; the verifier also received the planner's
steps through its artifact.
**Cause:** Tick criteria covered only generic artifact shape and `split_file`,
while the artifact included the same mutable plan list handed to dry-run.
**Prevention:** Added a detached `filesystem_checks` predicate that reruns
the supported check DSL in the sandbox, removed planner steps from the
artifact, and added corruption/rollback and alias-isolation tests. Full suite
passes 316 tests.

**Test-only slip:** Removing an import while editing a neighboring rollback
test made the split-corruption test raise `NameError`. Restored the local
`Path` import and reran both split rollback acceptance tests successfully;
this did not affect implementation behavior.

## 2026-11-29 — File-content criterion rejected intentional intermediate writes

**Error:** The first full suite after adding content verification had 13
failures and 8 errors. A file written during plan preparation could be
intentionally overwritten or deleted by the final action before verification.
**Cause:** The first implementation attached a final-state predicate to every
successful write-like step and matched only by operation, so it treated an
intermediate artifact as the final outcome.
**Prevention:** Restrict the criterion to the final file-producing plan step
and match both operation and exact path. Write, append, delete-preparation,
curiosity, lifecycle, and behavior checks pass; the full suite passes 319 tests
in 908.313 seconds.

## 2026-11-29 — Filesystem mutation status trusted without checking final state

**Error:** Successful `delete`, `move`, or `mkdir` results could be invalidated
before verification without preventing tick commit.
**Cause:** No independent operation-specific post-state predicate existed.
**Prevention:** Added detached `filesystem_effect` criteria that check path
absence, directory existence, and byte-preserving moves. Corruption tests
verify rollback residue is zero; the full suite passes 323 tests.

**Test-only slip:** The first mkdir fault injection removed its directory
before later preparation steps ran, so those steps recreated it before the
verifier. Moved the injected removal to after the three preparation operations;
the test then exercised the intended post-action boundary.

**Scorecard wording regression:** The capability test requires the exact
phrase `file splits against pre-action source bytes`; the expanded evidence
line initially paraphrased it. Restored that phrase verbatim and reran the
focused capability check successfully.

## 2026-11-30 — First task-success deltas prematurely removed curiosity goals

**Error:** The first full run after separating task and prediction accuracy
failed two whole-organism tests: curiosity disappeared from the five-tick goal
set and from a ten-tick novelty-floor run.
**Cause:** Each newly measured operation had a `+1` task-accuracy delta from a
zero-history baseline. Averaging those initial successes across operations
treated task initiation as sustained learning progress and reduced curiosity
too quickly.
**Prevention:** Preserve each first success in task-attempt and success
statistics, but include task progress in curiosity homeostasis only after at
least two measured attempts for that operation. Focused lifecycle tests pass;
the corrected full suite passes 334 tests in 991.844 seconds.

**Test-session observation failure:** The first full-suite process ended
before its result could be read; polling returned an unknown process id and
process inspection showed no live unittest. Reran the full suite to completion
and recorded its actual 334-test result.

## 2026-11-30 — External acceptance contract edge cases

**Errors:** Initial task acceptance fixtures used `file_equals`, which accepts
a path artifact rather than the tick's detached observation artifact, and a
missing-acceptance test also omitted required action steps. A validator test
expected the shorter error phrase `unknown kind`. The first criterion binding
test also demonstrated that a task could name a pre-existing file unrelated to
its requested action and still parse.
**Causes:** The acceptance interface had not yet been bound to the tick artifact
shape or the task action sequence; test fixture validation order and wording
were also wrong.
**Prevention:** Task contracts now require a supported non-generic predicate
bound to the same operation and operands as a declared step. JSON strings for
`file_content.expected` are normalized to bytes. The missing-acceptance test
supplies a valid step so it reaches the intended guard. Verifier validation
reports the explicit `unknown criterion kind` error. Focused integration tests
verify successful external acceptance and zero-residue rollback on a failed
predicate.

**Error:** A truncated JSON task envelope containing the task discriminator was
initially treated as an ordinary message.
**Cause:** JSON parsing returned `None` for every decode error.
**Prevention:** Malformed text containing the task marker is rejected and logged
as invalid task input; unrelated non-JSON chat remains an ordinary message.

**Error:** An accepted multi-step external task initially marked its terminal
operation as a measured skill task, contaminating operation-specific task
success rates with whole-objective outcomes.
**Cause:** Local task-verification flags were reused for an external objective
whose acceptance may depend on several different operations.
**Prevention:** External task acceptance is recorded in a separate tick/self
model record; its steps do not increment operation-specific measured task
attempts. The acceptance integration test asserts both the task result and the
unchanged per-operation task count.

**Test-authoring errors:** The new fingerprint test initially asserted the
returned count after deliberately mutating that returned dict; the capability
test also required the exact `unseen transitions` limit phrase after the
scorecard wording changed.
**Cause:** Assertions did not account for their own local mutation and omitted
an existing evidence phrase required by the scorecard regression test.
**Prevention:** Capture the count before mutation and preserve the established
limit phrase. The semantic fingerprint itself remains detached and the focused
semantic, world-model, tick, planner, capability, and conformance suite passes.

## 2026-11-30 — World-state fingerprinting exceeded tick budget

**Error:** The first complete suite after adding semantic and budget state to
every world capture failed two behavior gates: the 400-tick determinism run and
watchdog recovery each exceeded the existing five-second tick timeout. A
focused rerun also tripped during seeded behavior setup at dry-run after 5.485
seconds.
**Cause:** Every capture reloaded and re-serialized the full semantic store,
including for unrelated filesystem-only actions. Cache validation still read
file metadata on every capture.
**Prevention:** Semantic fingerprints are cached while their atomically replaced
store file is unchanged, and world captures include belief/resource state only
for actions that depend on or change those domains. Filesystem-only captures no
longer read semantic or budget stores. The 5-second timeout remains unchanged;
the full behavior suite must pass before this change is accepted.

**External test error:** The next full run completed 349 of 350 tests and the
live arXiv search test received HTTP 429 (`Unknown Error`). All local world,
memory, and behavior checks completed; this response is external rate limiting,
not a changed assertion or swallowed request.
**Prevention:** Do not retry in a tight loop. Retest the same unmodified
arXiv-backed test after a backoff; no test was weakened and no synthetic
response substituted.

**Resolution:** After a 30-second backoff, the unchanged arXiv search test
passed in 15.990 seconds. The following complete suite passed all 350 tests in
969.563 seconds. The external rate limit was transient; the test and timeout
were left unchanged.

## 2026-11-30 — Outcome-aware action selection regression

**Test failure:** The new acceptance test showed the selector chose the
high-success action only once across 32 seeded equal-exposure states, below the
required 24 choices.
**Cause:** Strict least-attempt tie-breaking ignored verified success counts,
so experience never changed action preference.
**Prevention:** Rank feasible actions by smoothed verified task-success rate
plus an exposure exploration bonus, constrained to a two-attempt band around
the least-exposed action. The 32-seed test now passes and behavior gates remain
green.

**Test-fixture error:** An existing goal-progress test provided `task_attempts`
without the corresponding `task_successes`; the new selector correctly treated
that incomplete record as malformed neutral evidence, changing the selected
action.
**Prevention:** Make the fixture represent a valid persisted skill record by
including its measured success count. No production validation was relaxed.

**Evidence-test wording error:** The new capability test required the exact
phrase `verified task success`, while the catalog expressed the same evidence
as `task-success rates`.
**Prevention:** Use consistent plain wording in the evidence catalog and
regenerate both derived capability reports. The capability and cognition suites
then pass 72 tests.

## 2026-11-30 — Multi-step rollout integration checks

**Expected acceptance-test red:** The first rollout test could not import
`world_model.rollout`, confirming the missing behavior before implementation.
The first planner integration assertion then failed because `dry_run` had not
yet exposed the rollout. Both passed after implementation.
**Conformance failure:** Once implemented, the public-callable guard rejected
`rollout` until its signature was added to `MANIFEST.md`'s interface table and
`tests/test_conformance.py`.
**Test-selection error:** The planner test was initially placed under
`TestGoals` while invoked as `TestPlan`; it was moved into the correct class.
**Prevention:** Keep module signature registration and test ownership aligned
with their contracts; the focused 106-test set now passes.
**Resolution:** The complete suite passes 358 tests in 859.746 seconds,
including behavior gates; compileall and `git diff --check` pass.

## 2026-11-30 — Prequential calibration acceptance

**Expected acceptance-test red:** The chronological forecast test initially
could not import `world_model.calibrate`, confirming no calibration path
existed. After that path was added, the scorecard test failed because it did
not yet distinguish predictive calibration from semantic-belief confidence.
**Prevention:** Add a prequential Brier/ECE diagnostic and a separate
evidence-catalog entry while keeping belief-confidence calibration explicitly
Absent. Focused checks pass, followed by a complete 361-test pass in 717.058
seconds; compileall and `git diff --check` pass.

## 2026-11-30 — Targeted counterevidence search

**Expected acceptance-test red:** The initial targeted challenge test failed
because `research.explore.challenge` did not exist. The lifecycle integration
test also confirmed that a weak stored belief was ignored during rest.
**Prevention:** Add a checkpointed targeted query that validates candidate
contradictions against the exact target fact id, and prioritize unchallenged
low-confidence facts at rest. Failed and empty searches remain non-disconfirming.
The focused 51-test set and full 366-test suite pass in 744.142 seconds;
compileall and diff checks pass.

## 2026-11-30 — Hypothesis generation acceptance

**Expected acceptance-test red:** The new competing-context test failed to
import `world_model.hypothesize`, confirming transition storage had no
hypothesis-generation path.
**Prevention:** Record the normalized action alongside each new observation and
generate supported contextual outcome associations with episodic provenance,
an explicit observation to collect, and a non-causal limitation. Histories
without two supported contexts return insufficient evidence. Focused tests
pass; the complete suite passes all 369 tests in 951.141 seconds.


## 2026-11-30 — Hypothesis evaluator acceptance and provenance

**Expected acceptance-test red:** Importing the planned evaluator failed because
`evaluate_hypothesis` had not been implemented. The first implementation test
then exposed that generated candidates did not preserve their normalized action,
so eligible later episodes could not be selected.
**Prevention:** Implemented a contract-first evaluator and added action plus
baseline outcome provenance to candidates. Tests now require no in-sample
scoring, later exact-action held-out scoring, and input-shape validation. Focused
world-model tests pass; full-suite result is pending.


## 2026-11-30 — Full suite invoked with the wrong interpreter

**Failure:** The host-Python full run failed the PDF extraction test because
`pypdf` was not installed in the distro-managed interpreter; dependent live
research checks also failed during that run. The structured action test passed
on immediate rerun in the project venv.
**Cause:** The full suite was invoked with `python` instead of the repository's
`.venv/bin/python`, despite the documented optional dependency setup.
**Prevention:** Run the complete suite with
`.venv/bin/python -m unittest discover -s marrow/tests -t .`. That run passes
371 tests in 944.906 seconds. No tests or implementation were weakened.

## 2026-11-30 — External task accepted with an uncovered action

**Expected acceptance-test red:** A two-write task whose acceptance checked only
the first output parsed successfully, although the second action had no
predicate. **Cause:** task parsing checked whether any criterion covered any
step, not whether the whole sequence had coverage. **Prevention:** require a
same-operation, same-operand criterion for each declared step and reject the
first uncovered step. The red test now passes. Task/core/capability checks pass 73 tests; the full
suite passes 372 tests in 935.335 seconds.

## 2026-11-30 — Affect label had no decision effect

**Expected acceptance-test red:** Five distinct drive profiles all generated the
same action-choice distribution under equal skill evidence. **Cause:** the tick
computed and logged `affect`, while the goal action selector never read it.
**Prevention:** derive bounded mood weights over already eligible, equally
ranked actions and pass them through the seeded RNG. The weights cannot bypass
the verified-success ranking or exploration floor. Targeted affect and
competence-selection tests pass; full suite verification is pending.

## 2026-11-30 — No reusable procedure could be formed or invoked

**Expected acceptance-test red:** The initial learner test failed because the
self-model had no `procedures` record. The end-to-end procedure invocation could
not resolve any `procedure_id`. **Cause:** successful external tasks were logged
only as outcomes; their action sequences were not consolidated into procedural
memory. **Prevention:** persist bounded accepted examples, induce typed scalar
slots only after two distinct same-structure examples, and resolve invocations
before normal task validation. Unknown references, incomplete or extra slot
bindings, and type mismatches are rejected. Focused tests pass 116 tests; the full suite passes 378 tests in 914.053
seconds.


## 2026-11-30 — Ordinary JSON metadata misread as a procedure call

**Expected acceptance-test red:** A plain JSON inbox message with a
`procedure_id` key was rejected as an invalid procedure request. **Cause:** the
resolver inspected that field before checking the task discriminator.
**Prevention:** procedure expansion now requires the explicit `marrow_task`
marker; unrelated JSON continues through the ordinary observation path. The
regression test passes; a refreshed full suite is pending.


**Resolution verification:** The discriminator fix passes 117 focused
self-model, task, tick, conformance, and capability tests; the complete suite
passes all 379 tests in 769.223 seconds.

## 2026-11-30 — Project queue normalization and deduplication errors

**Failure:** Project enqueue first raised `TypeError` because validated
`file_content.expected` values had already been normalized to bytes before JSON
serialization. After that fix, project dequeue raised `TypeError` by treating a
`(task, text, metadata)` tuple as a mapping. **Cause:** normalization was reused
across the wire-format boundary, and the expanded-row tuple was not unpacked at
the deduplication check. **Prevention:** serialize each row from the validated
source JSON fields and inspect its explicit metadata element. Task, whole-life,
capability, and conformance tests pass; the complete suite passes all 382 tests
in 791.481 seconds.

## 2026-11-30 — Belief calibration entry points missing from implementation

**Expected acceptance-test red:** The first resolution test raised
`AttributeError` because `research.beliefs.resolve` did not exist. **Cause:**
the store retained only asserted facts and had no outcome-recording path.
**Prevention:** added checkpointed, source-distinct binary resolutions and
fixed-bin Brier/ECE diagnostics without rewriting beliefs. The first
conformance rerun then rejected the two newly public functions because the
signature table still expected only `assert_` and `contradict`; the API table
now lists the contracted signatures. A failure-injection test then left an
actual `.tmp` file after a mocked write error. Checkpoint rollback intentionally
ignores staging files, so `resolve` now removes its staging path explicitly
before rollback; the test proves no temp residue and no checkpoint remains.
The capability scorecard test initially still expected calibration to be
Absent; updated it to Emerging and checks the external-source limits.

The first complete-suite run then failed only on that stale capability
expectation; it also reported two environment errors because sandbox policy
blocked arXiv DNS and local HTTP binding. With network and loopback enabled,
the corrected full suite passes all 386 tests in 1,274.275 seconds. Focused
belief, capability, conformance, and lifecycle tests pass 41 tests.

## 2026-12-01 — Contradictory task objective and acceptance predicate

**Failure:** A version 1 inbox task could claim “remove every password” while
writing a password and supplying a byte-level predicate that accepted the
write. The tick committed it because the verifier correctly checked only the
sender's predicate.

**Cause:** Free-form objective text and executable acceptance predicates were
separate sender-controlled fields with no trusted mapping between them.

**Prevention:** Version 2 removes both fields. A narrow typed file-content goal
generates the verifier predicate, and only one matching file action is
supported. Version 1 messages and already queued version 1 records are
rejected. This prevents that dual-specification exploit; it does not determine
whether the sender's typed goal matches human intent or is worthwhile.

**Verification:** An end-to-end regression confirms the legacy exploit is
rejected before its write executes. 120 focused task, tick, whole-organism,
self-model, capability, conformance, and entry tests pass. The full suite was
not run.

## 2026-12-01 — ScienceWorld close left JVM resources to implicit cleanup

**Failure:** The first adapter integration tests emitted `ResourceWarning` for
an open Java-process stdin and ScienceWorld's temporary object-tree directory
after `ScienceWorldEnv.close()`.

**Cause:** The pinned library's public `close()` sends its shutdown signal but
does not close the child stdin, wait for the JVM, or explicitly clean its
temporary directory.

**Prevention:** The adapter closes the owned child pipe and temporary directory,
waits for JVM exit, and terminates/kills only that owned process if it exceeds
the bounded wait. A cleanup regression checks process exit and directory
removal; focused tests pass with `ResourceWarning` promoted to an error.

## 2026-12-01 — ScienceWorld gold commands absent from listed legal actions

**Failure:** Training gold-path collection initially stopped on `freeze`
variation 0 because the gold sequence included `pick up metal pot` when that
command was absent from the current `valid_actions` list. Submitting that
train-only command advanced the simulator and produced “You move the metal pot
to the inventory.”

**Cause:** In this observed case, the simulator accepted a reference command
that its current legal-action list did not expose. The list is therefore not a
complete enumeration of commands the simulator parser may accept.

**Prevention:** Train collection counts absent reference commands instead of
silently assuming list completeness. The heuristic still selects only exact
actions in the current legal-action list; no simulator-accepted but unlisted
command is emitted by the policy.

**Verification:** Across successful official training variations, 150
reference commands were absent from the listed actions. The pilot has separate
tests for legal-action filtering and completed the preregistered train
collection. The full train-only finding and its limits are in
`RESEARCH_ROADMAP.md`.

## 2026-12-01 — ScienceWorld freeze heuristic failed completion gate

**Failure:** On the frozen 27-episode test comparison, the heuristic scored
better on average than random control but failed the preregistered gate because
24/27 candidate episodes reached the 100-action limit without simulator
termination. Only 3/27 candidate episodes terminated, and none scored 100.

**Cause:** The observed policy uses nearest-neighbor retrieval and legal-action
filtering but has no demonstrated progress or repeated-state detector. This is
a plausible contributor, not an isolated causal diagnosis; action-trace
analysis was not preregistered or performed.

**Prevention:** Preserve the failed result and do not tune against this now
exposed split or report the score gain as task success. Any future confirmatory
iteration needs a new task/split and a preregistered progress/completion
criterion before exposure.

**Verification:** The gate recorded 24 step-limit truncations, zero invalid
actions, 3/27 completions, and a failed overall status despite a passing paired
score comparison. Every paired outcome is retained in `RESEARCH_ROADMAP.md`.
