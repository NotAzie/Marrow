"""Single randomness funnel. Contract: contracts/core/rng.md"""

import bisect
import random


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Rng:
    """Rng(seed). Every random draw in the organism goes through this class.

    Draws come from one `random.Random` instance seeded once, so a given seed
    and call sequence reproduce the same results in any process.
    """

    def __init__(self, seed):
        self._random = random.Random(seed)

    def choice(self, seq):
        """One element of `seq`, uniformly."""
        return seq[self._index(len(seq))]

    def pick(self, seq):
        """The integer index of one element of `seq`, uniformly."""
        return self._index(len(seq))

    def float(self, lo=0.0, hi=1.0):
        """A float in [lo, hi)."""
        if not _is_number(lo) or not _is_number(hi):
            raise TypeError("float(lo, hi) needs numbers")
        if lo >= hi:
            raise ValueError(f"float(lo, hi) needs lo < hi, got lo={lo} hi={hi}")
        return lo + (hi - lo) * self._random.random()

    def weighted(self, items, weights):
        """One element of `items`, with probability proportional to its weight."""
        if len(items) != len(weights):
            raise ValueError("items and weights must be the same length")
        if not items:
            raise ValueError("weighted() needs at least one item")
        cumulative = []
        total = 0.0
        for weight in weights:
            if not _is_number(weight) or weight < 0:
                raise ValueError("weights must be non-negative numbers")
            total += weight
            cumulative.append(total)
        if total <= 0:
            raise ValueError("weights must not all be zero")
        target = self._random.random() * total
        return items[bisect.bisect_right(cumulative, target)]

    def _index(self, length):
        if length == 0:
            raise ValueError("cannot choose from an empty sequence")
        return self._random.randrange(length)
