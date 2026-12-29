"""Write native/constants.h: the numbers that the compiled special functions look up.

Usage (from the repository root)::

    python tools/kernel_tables.py            # write the file
    python tools/kernel_tables.py --check    # exit with 1 if it is not up to date

The numbers belong to Python modules of the library, which derive them or say where they
come from. They are written in hexadecimal notation, so the C file has the same bits
(ADR-0718). ``tests/test_kernel_laws.py`` runs the check.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "native" / "constants.h"
HEADER = """\
/* Numbers that the special functions look up. tools/kernel_tables.py writes them from
 * the Python modules that own them. Do not change them here. */
#ifndef UNCERTIS_CONSTANTS_H
#define UNCERTIS_CONSTANTS_H
"""


def row(numbers: Iterable[float], width: int) -> str:
    """Return numbers in braces, a few in each line."""
    texts = [number.hex() for number in numbers]
    lines = [
        "     " + ", ".join(texts[k : k + width]) for k in range(0, len(texts), width)
    ]
    return "    {\n" + ",\n".join(lines) + ",\n    },"


def table(name: str, note: str, rows: Sequence[Sequence[float]], width: int) -> str:
    """Return the definition of a table with two indices."""
    head = f"static const double {name}[{len(rows)}][{len(rows[0])}] = {{"
    body = "\n".join(row(numbers, width) for numbers in rows)
    return f"/* {note} */\n{head}\n{body}\n}};\n"


def column(name: str, note: str, numbers: Sequence[float]) -> str:
    """Return the definition of a table with one index."""
    head = f"static const double {name}[{len(numbers)}] = {{"
    rows = [f"    {v.hex()}," for v in numbers]
    return "\n".join([f"/* {note} */", head, *rows, "};\n"])


def text() -> str:
    """Return the contents of the file."""
    sys.path.insert(0, str(ROOT / "src"))
    from uncertis.numerics.special import _double_double as twofold
    from uncertis.stats.distributions import _special as special

    logarithms = [twofold._table_log(index) for index in range(45, 92)]
    # One row for every power of eta, because all sums over it run side by side.
    powers = list(zip(*special._TEMME_COEFFICIENTS, strict=True))
    parts = [
        HEADER,
        table(
            "log_of_64ths",
            "log(k / 64) for k = 45 .. 91, as a double and its rounding error",
            logarithms,
            2,
        ),
        table(
            "temme",
            "Coefficients of eta^p in c_k(eta): a row for each p, a column for each k",
            powers,
            3,
        ),
        column(
            "log_gamma_series",
            "(-1)^k (zeta(k) - 1) / k for k = 2 .. 27",
            special._LOG_GAMMA_SERIES,
        ),
        column(
            "sinhc",
            "The series of log(sinh(v / 2) / (v / 2)) in powers of v^2",
            special._log_sinhc_coefficients(),
        ),
        "#endif\n",
    ]
    return "\n".join(parts)


def main(arguments: list[str] | None = None) -> int:
    """Write the file, or compare it."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="only compare")
    options = parser.parse_args(arguments)
    wanted = text()
    if options.check:
        same = TARGET.exists() and TARGET.read_text(encoding="utf-8") == wanted
        print(f"{TARGET.relative_to(ROOT)} is {'' if same else 'not '}up to date")
        return int(not same)
    TARGET.write_text(wanted, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
