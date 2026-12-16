# core/rng.py

**Purpose:** Be the only place randomness enters the organism.

**Signature:** `class Rng(seed)` with methods `choice(seq)`, `pick(seq)`, `float(lo=0.0, hi=1.0)`, `weighted(items, weights)`, `export_state()`, and `load_state(state)`.

**Inputs:** `seed` = non-boolean int (any int, negative included); `seq` = indexable non-empty sequence; `lo`, `hi` = representable finite numbers with `lo < hi`; `items` = sequence; `weights` = sequence of finite non-negative numbers, same length as `items`, not all zero.

**Outputs:** `choice(seq)` returns one element of `seq`; `pick(seq)` returns the integer index of one element of `seq`; `float(lo, hi)` returns a float in `[lo, hi)`; `weighted(items, weights)` returns one element of `items` with probability proportional to its weight.

**Failure modes:** non-integer or boolean seed (TypeError); empty sequence (ValueError) for `choice`/`pick`/`weighted`; non-numeric or boolean bounds (TypeError); non-finite or unrepresentable bounds, non-finite weights, `lo >= hi`, length mismatch, negative or all-zero weights (ValueError); missing seed (TypeError).

**Invariant:** All randomness funnels here. No other module may call `random`, `secrets`, `os.urandom`, or `numpy.random`. `float` stays finite and in `[lo, hi)` even when the finite span overflows; `weighted` delegates to `random.Random.choices` and rescales weights only when their cumulative total overflows. Same seed plus same sequence of calls yields the same sequence of results, in any process. JSON-round-tripped state from `export_state()` restores the exact random stream; malformed state is rejected.
