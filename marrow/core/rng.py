"""Single randomness funnel. Contract: contracts/core/rng.md"""

import bisect
import math
import random


def _is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


class Rng:
    """Rng(seed). Every random draw in the organism goes through this class.

    Draws come from one `random.Random` instance seeded once, so a given seed
    and call sequence reproduce the same results in any process.
    """

    def __init__(self, seed):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an int")
        self._random = random.Random(seed)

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
        cumulative = []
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
                continue
            cumulative.append(total)
        if not overflowed and total == 0:
            raise ValueError("weights must not all be zero")
        if overflowed:
            cumulative = []
            maximum = max(weights)
            total = 0.0
            for weight in weights:
                if weight == 0:
                    scaled = 0.0
                else:
                    try:
                        scaled = weight / maximum
                    except OverflowError:
                        scaled = math.exp(math.log(weight) - math.log(maximum))
                total += scaled
                cumulative.append(total)
        target = self._random.random() * total
        index = min(bisect.bisect_right(cumulative, target), len(items) - 1)
        return items[index]

    def _index(self, length):
        if length == 0:
            raise ValueError("cannot choose from an empty sequence")
        return self._random.randrange(length)
