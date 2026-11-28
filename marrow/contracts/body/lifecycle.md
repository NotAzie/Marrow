# body/lifecycle.py

**Purpose:** Coordinate checkpointed work cycles and real rest when the resource budget runs low.

**Signature:** `advance(state) -> report`, `rest(state) -> report`

**Inputs:** `state` — the current `core/state.py` State; `advance` may run a tick or return a rest transition.

**Outputs:** `advance` returns `{"kind", "state", "checkpoint_id"}`; `kind` is `tick` or `rest`, and a tick report also carries no sleep report. `rest` returns the same state/checkpoint fields plus `sleep`, the report from `memory/consolidate.py`, and `research` (a report from `research/explore.py` or None when curiosity does not warrant a paper read).

**Failure modes:** budget, checkpoint, consolidation, or tick failures propagate only after the lifecycle checkpoint is undone; this includes process-level interruption delivered as `KeyboardInterrupt`; an invalid or unavailable checkpoint is refused by the owning module.

**Model:** each work cycle checks that `WORK_COST` units remain, takes an outer checkpoint for the caller's commit boundary, and calls `core/tick.py`. Individual mutating steps spend their own units after `hands/exec.py` checkpoints them. If less than `WORK_COST` remains, lifecycle rests instead. Rest checkpoints first and replenishes the budget inside that checkpoint. If curiosity is at least `RESEARCH_THRESHOLD` (0.7), it chooses the least-attempted question from `research/explore.py`, searches and reads one arXiv paper not previously attempted, checks extracted claims against held beliefs, and stores surviving claims with the paper id; its report is included in the rest record. The complete source-id history comes from the persistent self-model ledger, merged with recent episodic history for recovery, so failed or old source ids do not fall out of a bounded log window. Rest then consolidates recent episodic claims into sourced semantic facts, lowers the energy drive to model recovery, appends a `rest` episode and first-person narrative, and folds that episode and research report into the self-model. Rest does not advance the tick count or create a second journal entry for the same wake. The returned checkpoint id lets `main.py` roll the transition back if its state file cannot be committed.

**Invariant:** The lifecycle never starts work that the remaining budget cannot fund; every charge and rest mutation occurs after a checkpoint, and successful rest changes semantic memory, budget, energy, research history and self-model as one rollback unit. Any raised `BaseException` during a transition attempts to consume its checkpoint by reverting the transition before propagating.
