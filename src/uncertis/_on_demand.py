"""Packages that load a name when somebody asks for it.

A package of this library offers the names of many modules. It could import all of
them, but then ``from uncertis.inverse.filtering import kalman_filter`` loads 965
modules and takes two seconds, and 21 of these modules are needed. So a package only
knows where its names are. The first use of a name loads its module.

For its user a package behaves as if it had imported everything: ``from package import
name``, ``package.name``, ``from package import *``, ``dir(package)`` and
``help(package)`` do what they did, and every name is the same object in every place.

The import statements stand in every package file as before, but under ``if
TYPE_CHECKING``. Type checkers and editors read them there. The program
``tools/generate_name_table.py`` reads them as well and writes the table
``uncertis/_where.py`` that is used here.

Main entry points:
    ``names_of``: the functions ``__getattr__`` and ``__dir__`` of a package.

Assumptions:
    Importing a module has no effect that another module relies on without importing
    it. ``tests/test_names_on_demand.py`` imports every module first in a new process.

Common pitfalls:
    - A name that was added to a package file and not to the table cannot be imported.
      The test of the table says so.
    - Some functions have the name of their module, such as ``gmres``. The attribute of
      the package is the function, also after an import of the module.

References:
    [REF-PEP-562].

"""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any

from uncertis._scimeta import source as _source
from uncertis._where import MODULES, SAME_AS_A_MODULE

__all__ = ["names_of"]


class _Package(ModuleType):
    """A package that offers functions with the names of their modules.

    After the first import of a module, Python stores the module in the package under
    its name. Here that would hide the function.

    References:
        [REF-PEP-562].

    """

    @_source("REF-PEP-562", where=None, relation="background")
    def __setattr__(self, name: str, value: Any) -> None:
        """Store an attribute unless it is a module with the name of a function.

        References:
            [REF-PEP-562]. No mathematical equation is evaluated.

        """
        hides = name in SAME_AS_A_MODULE[self.__name__] and isinstance(
            value, ModuleType
        )
        if not hides:
            super().__setattr__(name, value)


@_source("REF-PEP-562", where=None, relation="background")
def _submodule(package: str, name: str) -> ModuleType:
    """Return a module of a package, loaded if necessary.

    Raises:
        AttributeError: If the package has no such module.

    References:
        [REF-PEP-562]. No mathematical equation is evaluated.

    """
    path = f"{package}.{name}"
    if name.isidentifier() and not name.startswith("__"):
        try:
            __import__(path)
        except ModuleNotFoundError as error:
            if error.name != path:
                raise
        else:
            return sys.modules[path]
    raise AttributeError(f"module {package!r} has no attribute {name!r}")


@_source("REF-PEP-562", where=None, relation="background")
def names_of(package: str) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return ``__getattr__`` and ``__dir__`` for a package.

    Args:
        package: Full name of the package.

    Returns:
        ``__getattr__``, which loads the module that defines a name and stores the
        value in the package, so it is called once for a name; and ``__dir__``.

    References:
        [REF-PEP-562]. No mathematical equation is evaluated.

    """
    places = {
        name: module
        for module, names in MODULES.get(package, {}).items()
        for name in names.split()
    }
    if package in SAME_AS_A_MODULE:
        sys.modules[package].__class__ = _Package

    @_source("REF-PEP-562", where=None, relation="background")
    def load(name: str) -> Any:
        """Return a name or a module of the package.

        Raises:
            AttributeError: If the package has neither.

        References:
            [REF-PEP-562]. No mathematical equation is evaluated.

        """
        module = places.get(name)
        if module is None:
            return _submodule(package, name)
        __import__(module)
        value = getattr(sys.modules[module], name)
        setattr(sys.modules[package], name, value)
        return value

    @_source("REF-PEP-562", where=None, relation="background")
    def listed() -> list[str]:
        """Return the names of the package, loaded or not.

        The two names that only the package itself needs are left out.

        References:
            [REF-PEP-562]. No mathematical equation is evaluated.

        """
        found = {*vars(sys.modules[package]), *places}
        return sorted(found - {"TYPE_CHECKING", "names_of"})

    return load, listed
