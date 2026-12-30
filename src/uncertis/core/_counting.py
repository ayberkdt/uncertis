"""The lock for counts that several threads change.

``count += 1`` reads a number, adds one and stores the sum. Under the global lock of
Python no other thread comes in between these steps. Without it (Python 3.13t and later)
two threads can read the same number, and one of the two events is forgotten. Counts
that are reported as exact, and limits that rest on them, are changed under a lock
there. Elsewhere the lock would only cost time.

It is held for less than a microsecond, so there is one for all counts, and objects with
counts can still be copied and pickled. No code of the user may run while it is held.

Decision record: docs/adr/ADR-0717-other-systems-and-no-global-lock.md

"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from threading import Lock
from typing import Final

__all__ = ["AT_THE_SAME_TIME", "COUNTING"]

_has_global_lock: Callable[[], bool] = getattr(sys, "_is_gil_enabled", lambda: True)
#: Whether several threads run Python code at the same time.
AT_THE_SAME_TIME: Final = not _has_global_lock()
COUNTING: Final = Lock()

if AT_THE_SAME_TIME and hasattr(os, "register_at_fork"):
    # Another thread may hold the lock when a process is copied, and nobody would give
    # it back in the copy.
    os.register_at_fork(
        before=COUNTING.acquire,
        after_in_parent=COUNTING.release,
        after_in_child=COUNTING.release,
    )
