"""Single randomness funnel. Contract: contracts/core/rng.md"""

import math
import random


def _is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


class Rng:
    """Rng(seed). Every random draw in the organism goes through this class.

    Draws come from one `random.Random` instance seeded once, so a given seed
    and call sequence reproduce the same results in any process. State can be
    exported and restored to continue a persisted random stream.
    """

    def __init__(self, seed):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an int")
        self._random = random.Random(seed)

    def export_state(self):
        """Return JSON-compatible state for exact continuation of this stream."""
        version, internal, gauss_next = self._random.getstate()
        return {
            "version": version,
            "internal": list(internal),
            "gauss_next": gauss_next,
        }

    def load_state(self, state):
        """Restore a state produced by `export_state`, rejecting malformed values."""
        if not isinstance(state, dict) or set(state) != {
            "version",
            "internal",
            "gauss_next",
        }:
            raise ValueError("invalid RNG state")
        version = state["version"]
        internal = state["internal"]
        gauss_next = state["gauss_next"]
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or not isinstance(internal, list)
            or any(isinstance(value, bool) or not isinstance(value, int) for value in internal)
            or (
                gauss_next is not None
                and (
                    isinstance(gauss_next, bool)
                    or not isinstance(gauss_next, float)
                    or not math.isfinite(gauss_next)
                )
            )
        ):
            raise ValueError("invalid RNG state")
        candidate = random.Random()
        try:
            candidate.setstate((version, tuple(internal), gauss_next))
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid RNG state") from exc
        self._random.setstate(candidate.getstate())

    def choice(self, seq):
        """One element of `seq`, uniformly."""
        return seq[self._index(len(seq))]

    def pick(self, seq):
        """The integer index of one element of `seq`, uniformly."""
        return self._index(len(seq))

    def float(self, lo=0.0, hi=1.0):
        """A float in [lo, hi)."""
        if (
            isinstance(lo, bool)
            or not isinstance(lo, (int, float))
            or isinstance(hi, bool)
            or not isinstance(hi, (int, float))
        ):
            raise TypeError("float(lo, hi) needs numbers")
        try:
            lo, hi = float(lo), float(hi)
        except OverflowError as exc:
            raise ValueError("float(lo, hi) needs representable finite bounds") from exc
        if not math.isfinite(lo) or not math.isfinite(hi):
            raise ValueError("float(lo, hi) needs finite bounds")
        if lo >= hi:
            raise ValueError(f"float(lo, hi) needs lo < hi, got lo={lo} hi={hi}")
        unit = self._random.random()
        span = hi - lo
        value = (
            lo + span * unit
            if math.isfinite(span)
            else lo * (1.0 - unit) + hi * unit
        )
        return min(math.nextafter(hi, -math.inf), max(lo, value))

    def weighted(self, items, weights):
        """One element of `items`, with probability proportional to its weight."""
        if len(items) != len(weights):
            raise ValueError("items and weights must be the same length")
        if not items:
            raise ValueError("weighted() needs at least one item")
        total = 0.0
        overflowed = False
        for weight in weights:
            if not _is_number(weight) or weight < 0:
                raise ValueError("weights must be non-negative numbers")
            if overflowed:
                continue
            try:
                total += weight
            except OverflowError:
                overflowed = True
                continue
            if not math.isfinite(total):
                overflowed = True
        if not overflowed and total == 0:
            raise ValueError("weights must not all be zero")
        if overflowed:
            maximum = max(weights)
            scaled_weights = []
            for weight in weights:
                if weight == 0:
                    scaled = 0.0
                else:
                    try:
                        scaled = weight / maximum
                    except OverflowError:
                        scaled = math.exp(math.log(weight) - math.log(maximum))
                scaled_weights.append(scaled)
            weights = scaled_weights
        return self._random.choices(items, weights=weights, k=1)[0]

    def _index(self, length):
        if length == 0:
            raise ValueError("cannot choose from an empty sequence")
        return self._random.randrange(length)
