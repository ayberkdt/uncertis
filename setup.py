"""Build the optional compiled kernels (ADR-0701).

``pip install .`` builds the pure Python wheel. With ``UNCERTIS_COMPILED=1`` in the
environment the extension module ``uncertis.core._compiled`` is built as well, from the
C files in ``native/``. This needs a C11 compiler. All other settings are in
``pyproject.toml``.
"""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import Extension, setup

NATIVE = Path("native")


def kernels() -> list[Extension]:
    """Return the extension module if it is asked for."""
    wanted = os.environ.get("UNCERTIS_COMPILED", "0")
    if wanted not in ("", "0", "1"):
        raise SystemExit(f"UNCERTIS_COMPILED must be 0 or 1, got {wanted!r}")
    if wanted != "1":
        return []
    # Fused operations would change the last bits; the kernels refuse to run with them.
    flags = (
        ["/std:c11", "/O2", "/fp:precise"]
        if os.name == "nt"
        else ["-std=c11", "-O3", "-ffp-contract=off"]
    )
    return [
        Extension(
            "uncertis.core._compiled",
            sources=sorted(path.as_posix() for path in NATIVE.glob("*.c")),
            depends=sorted(path.as_posix() for path in NATIVE.glob("*.h")),
            include_dirs=[NATIVE.as_posix()],
            extra_compile_args=flags,
        )
    ]


setup(ext_modules=kernels())
