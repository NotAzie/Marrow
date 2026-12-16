# self/narrative.md

**Purpose:** Keep the organism's own account of its life, in its own voice.

**Signature:** `append(event)`, `read_recent()`

**Inputs:** `event` — JSON-native record with `t` (tick), `kind`, and what happened.

**Outputs:** `append` returns the narrative entry id; `read_recent()` returns the most recent entries, oldest first, in first person ("I tried…", "I noticed…").

**Failure modes:** non-JSON-native event (ValueError); event without `t` or `kind` (ValueError); file or directory synchronization error (OSError propagates; when called during a tick, the enclosing checkpoint rolls back the append before retry); empty narrative in `read_recent` returns `[]`.

**Model:** history lives in `$MARROW_DATA/narrative.jsonl`, one `{"id", "entry"}` record per line; append serializes ID allocation and file append under a local advisory lock, flushes and fsyncs the file, and syncs its parent directory before returning. The parent directory is synchronized when created. Successful sync calls do not guarantee survival under every filesystem/device power-loss mode. Ids are `nar-<n>` in write order. `read_recent` returns the newest `RECENT_LIMIT` (20) events, oldest first, as fresh copies with the store id merged in, and `[]` when nothing is written yet.

Every event carries `t` (a number), `kind` (a non-empty string) and `text` (a non-empty string). The voice is enforced, not assumed: `text` must start with `I` followed by a non-letter (`I read…`, `I've noticed…`), and a third-person record is refused with ValueError rather than rewritten — this module never edits what it is given, which is also why the store is append-only with no delete or update path.

**Invariant:** First person, append-only. Every entry is written in the organism's own voice, no entry is edited or deleted after write, and `read_recent` cannot change history.
