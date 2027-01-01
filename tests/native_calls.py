"""Which kernels use a function of the C files, directly or through others.

The files are read as text. A name counts as a call if a parenthesis follows it, and it
means the definition that the file can see. So a use that no argument ever reaches is
found as well, and a call through a pointer by the name of the pointer.
"""

from __future__ import annotations

import re
from functools import cached_property
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1] / "native"
_MACRO = re.compile(r"^#define (\w+)\((?:.*?\\\n)*.*$", re.M)
_FUNCTION = re.compile(
    r"^(?!typedef|struct|enum|extern|#)[A-Za-z_][^;{}=]*?\b(\w+)\s*\([^;{}]*\)\s*\n"
    r"\{(.*?)^\}",
    re.S | re.M,
)
_ENTRY = re.compile(r'\{"(\w+)",\s*(\w+)')
Place = tuple[str, str]


class Calls:
    """The functions and macros of the C files and what they call.

    Attributes:
        bodies: Text of every definition, by its file and its name.
        entries: File and function of every kernel.

    """

    def __init__(self, kernels: set[str]) -> None:
        """Read the files."""
        self.bodies: dict[Place, str] = {}
        self.entries: dict[str, Place] = {}
        self._includes: dict[str, list[str]] = {}
        for path in sorted(NATIVE.glob("*.[ch]")):
            text = re.sub(
                r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S
            )
            self._includes[path.name] = re.findall(r'#include "([\w.]+)"', text)
            for kernel, function in _ENTRY.findall(text):
                if kernel in kernels and path.suffix == ".c":
                    self.entries[kernel] = (path.name, function)
            for macro in _MACRO.finditer(text):
                place = path.name, macro[1]
                self.bodies[place] = self.bodies.get(place, "") + macro[0]
            plain = _MACRO.sub("", text)
            for function in _FUNCTION.finditer(plain):
                self.bodies[path.name, function[1]] = function[2]

    def visible(self, file: str) -> list[str]:
        """Return the file and everything that it includes."""
        found = [file]
        for name in found:
            found += [x for x in self._includes.get(name, []) if x not in found]
        return found

    @cached_property
    def _places(self) -> dict[str, list[str]]:
        """Return the files that define a name."""
        found: dict[str, list[str]] = {}
        for file, name in self.bodies:
            found.setdefault(name, []).append(file)
        return found

    def called(self, place: Place) -> list[Place]:
        """Return the definitions that one of them uses."""
        file, own = place
        found = []
        for name in {*re.findall(r"\b(\w+)\s*\(", self.bodies.get(place, ""))} - {own}:
            files = self._places.get(name, [])
            near = [x for x in self.visible(file) if x in files]
            found += [(x, name) for x in near[:1] or files]
        return found

    def users(self, pattern: str, *, without: frozenset[str] = frozenset()) -> set[str]:
        """Return the kernels that reach a text.

        Args:
            pattern: Regular expression for the text.
            without: Functions that are not followed. They decide for themselves.

        """
        wanted = re.compile(pattern)
        found = set()
        for kernel, start in self.entries.items():
            places = [start]
            for place in places:
                if wanted.search(self.bodies.get(place, "")):
                    found.add(kernel)
                    break
                more = self.called(place)
                places += [x for x in more if x not in places and x[1] not in without]
        return found
