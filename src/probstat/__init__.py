"""Deprecated alias of :mod:`uncertis`, the library's name before 0.28.

``import probstat.x.y`` returns the module that ``x.y`` became in
``uncertis`` (ADR-0452 moved most modules into domain subpackages; the table
is ``uncertis._moved.MOVED``), so both names refer to one module object and
``isinstance`` checks agree. Importing
this package warns once with :class:`DeprecationWarning`. The alias will be
removed in 0.30; import from :mod:`uncertis` instead.
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings
from types import ModuleType

import uncertis
from uncertis._moved import MOVED

__version__ = uncertis.__version__

_OLD = __name__
_NEW = "uncertis"

warnings.warn(
    "the package 'probstat' was renamed to 'uncertis'; "
    "import from 'uncertis' (the alias will be removed in 0.30)",
    DeprecationWarning,
    stacklevel=2,
)


def _target(fullname: str) -> str:
    """Return the ``uncertis`` module name that an old name refers to.

    The longest leading part of the old dotted path found in ``MOVED`` is
    replaced by its new path; the rest is kept.
    """
    parts = fullname[len(_OLD) + 1 :].split(".")
    for k in range(len(parts), 0, -1):
        new = MOVED.get(".".join(parts[:k]))
        if new is not None:
            return ".".join([_NEW, new, *parts[k:]])
    return ".".join([_NEW, *parts])


class _AliasLoader(importlib.abc.Loader):
    """Hand out the already imported ``uncertis`` module under the old name."""

    def __init__(self, target: str) -> None:
        self._target = target

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        """Import the target module and return it unchanged."""
        return importlib.import_module(self._target)

    def exec_module(self, module: ModuleType) -> None:
        """Do nothing: the target module is already executed."""


class _AliasFinder(importlib.abc.MetaPathFinder):
    """Resolve ``probstat.*`` names to the matching ``uncertis`` modules."""

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        """Return an alias spec for an old name, or ``None`` for any other."""
        if not fullname.startswith(_OLD + "."):
            return None
        new = _target(fullname)
        if importlib.util.find_spec(new) is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(new))


if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
