"""Build the optional compiled kernels (ADR-0701).

``pip install .`` builds the pure Python wheel. With ``UNCERTIS_COMPILED=1`` in the
environment the extension module ``uncertis.core._compiled`` is built as well, from the
C files in ``native/``. This needs a C11 compiler. All other settings are in
``pyproject.toml``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from setuptools import Extension, setup

NATIVE = Path("native")


def digest() -> int:
    """Return a number for the contents of the C files.

    ``uncertis.core.kernels`` forms the same number from the files of a checkout. It
    does not use a module that was built from other ones.
    """
    contents = b"".join(path.read_bytes() for path in sorted(NATIVE.glob("*.[ch]")))
    return int(hashlib.sha256(contents).hexdigest()[:15], 16)


def kernels() -> list[Extension]:
    """Return the extension module if it is asked for."""
    wanted = os.environ.get("UNCERTIS_COMPILED", "0")
    if wanted not in ("", "0", "1"):
        raise SystemExit(f"UNCERTIS_COMPILED must be 0 or 1, got {wanted!r}")
    if wanted != "1":
        return []
    # Fused operations would change the last bits; the kernels refuse to run with them.
    # These options stand behind those of the variable CFLAGS. If -ffast-math is among
    # them, it is taken back here, for the compiler and for the linker. The functions of
    # the module are hidden, so that the compiler may write them into their callers. The
    # time of a short loop changes by up to a tenth with its place in the memory; fixed
    # places keep a kernel from becoming slower when another one is added before it.
    unix = os.name != "nt"
    flags = (
        "-std=c11 -O3 -fno-fast-math -ffp-contract=off -fvisibility=hidden "
        "-falign-functions=64 -falign-loops=32"
        if unix
        else "/std:c11 /O2 /fp:precise"
    ).split()
    return [
        Extension(
            "uncertis.core._compiled",
            sources=sorted(path.as_posix() for path in NATIVE.glob("*.c")),
            depends=sorted(path.as_posix() for path in NATIVE.glob("*.h")),
            include_dirs=[NATIVE.as_posix()],
            # CFLAGS replaces the options of Python, among them NDEBUG.
            define_macros=[
                ("NDEBUG", None),
                ("UNCERTIS_SOURCES", f"{digest():#x}ULL"),
            ],
            extra_compile_args=flags,
            extra_link_args=["-fno-fast-math"] if unix else [],
        )
    ]


setup(ext_modules=kernels())
