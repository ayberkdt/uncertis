"""``mpmath`` for the tests, or the reason to skip them.

The library needs no other package, and its tests run without any as well. A file with
tests that compares with references of ``mpmath`` takes it from here. Where it is not
installed, the whole file is skipped.
"""

from __future__ import annotations

import unittest

try:
    import mpmath
except ImportError as error:
    raise unittest.SkipTest("mpmath is not installed") from error

__all__ = ["mpmath"]
