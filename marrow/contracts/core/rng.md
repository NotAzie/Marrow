# core/rng.py

**Purpose:** Be the only place randomness enters the organism.

**Signature:** `class Rng(seed)` with methods `choice(seq)`, `pick(seq)`, `float(lo=0.0, hi=1.0)`, `weighted(items, weights)`.

**Inputs:** `seed` = int (any int, negative included); `seq` = indexable non-empty sequence; `lo`, `hi` = floats with `lo < hi`; `items` = sequence; `weights` = sequence of non-negative numbers, same length as `items`, not all zero.

**Outputs:** `choice(seq)` returns one element of `seq`; `pick(seq)` returns the integer index of one element of `seq`; `float(lo, hi)` returns a float in `[lo, hi)`; `weighted(items, weights)` returns one element of `items` with probability proportional to its weight.

**Failure modes:** empty sequence (ValueError) for `choice`/`pick`/`weighted`; `lo >= hi` (ValueError); length mismatch (ValueError); negative or all-zero weights (ValueError); missing seed (TypeError).

**Invariant:** All randomness funnels here. No other module may call `random`, `secrets`, `os.urandom`, or `numpy.random`. Same seed plus same sequence of calls yields the same sequence of results, in any process.
