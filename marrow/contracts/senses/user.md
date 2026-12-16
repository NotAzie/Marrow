# senses/user.md

**Purpose:** Be the organism's single channel to and from the human.

**Signature:** `pending()`, `reply(text)`

**Inputs:** `text` — str to deliver to the human.

**Outputs:** `pending()` returns unread human messages in arrival order, oldest first, as `{"id", "text"}` dicts, and marks them read; `reply` returns a delivery id (`out-1`, `out-2`, ...).

**Store:** inbox `$MARROW_DATA/inbox.json`, a list of `{"id", "text", "read"}` records written by whoever speaks to the organism; `pending` serializes read/select/mark-read under the local advisory lock at `checkpoints/.user-channel.lock`, then rewrites atomically with `storage.atomic_write_text`, so concurrent local consumers do not return the same message and a second call returns `[]`. A failed rewrite leaves every message unread for a retry. Outbox `$MARROW_DATA/outbox.jsonl` uses the same lock to serialize delivery ID allocation and append; the record is file-fsynced and its parent directory synced before the id is returned. Both paths durably create their parent directory when missing. Successful sync calls are not guarantees against every filesystem/device power-loss mode. External inbox writers must coordinate separately; the local lock only protects MARROW readers and replies.

**Failure modes:** empty `text` (ValueError); non-string `text` (TypeError); file or directory synchronization error (OSError propagates; a sync error can occur after replacement/append, so the enclosing tick checkpoint must roll back before retry); channel unavailable (OSError propagates); a corrupt inbox (ValueError, nothing marked read); `pending` with nothing waiting returns `[]`, not an error.

**Invariant:** The only human channel. No other module reads human input or messages the human; all human-facing text and all human-originated text passes through here.
