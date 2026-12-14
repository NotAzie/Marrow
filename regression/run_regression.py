"""Frozen Tier/Capability regression runner executed before every cycle."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))


def main():
    suite = unittest.defaultTestLoader.discover(str(ROOT), pattern="test_*.py")
    if suite.countTestCases() == 0:
        print("NO_FROZEN_REGRESSION_TESTS_YET")
        return 0
    res = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
