# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Interface to the `xdesign <https://github.com/tomography/xdesign>`__ package.

The phantom generators of the `xdesign` package are used by a number of the
usage examples, and by :mod:`scico.flax.examples`. This module exists solely
so that they remain usable with a current `setuptools`, and re-exports the
components that scico and the examples require. Import them from here rather
than from `xdesign` directly.

The re-exported components are the phantom classes ``Foam``, ``SiemensStar``,
``SimpleMaterial``, ``Soil`` and ``UnitCircle``, and the function
``discrete_phantom``. They are documented by `xdesign` itself, and are not
documented again here, since they are not components of scico.

The problem it works around is that `xdesign` sets its own ``__version__`` by
calling ``pkg_resources.get_distribution`` when it is imported. The
``pkg_resources`` module was removed in `setuptools` 82.0.0, in favour of
:mod:`importlib.metadata`, and `xdesign` has had no release since 2022, so
``import xdesign`` fails with :exc:`ModuleNotFoundError` in an environment
with a current `setuptools`.

This module therefore makes a minimal stand-in for the small part of
``pkg_resources`` that `xdesign` needs available while `xdesign` is imported,
and withdraws it immediately afterwards. The stand-in is never visible to any
other package: `xdesign` refers to ``pkg_resources`` only while setting its
version string, and never again. Leaving a partial implementation of a
well-known module in place would be worse than its absence, since code that
tests for ``pkg_resources`` and adapts to not having it would instead find an
incomplete version of it.

Should a later release of `xdesign` stop using ``pkg_resources``, this module
can be reduced to a plain re-export, or removed in favour of importing
`xdesign` directly.
"""

import sys
import types
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version
from importlib.util import find_spec
from typing import Union


def _pkg_resources_stub() -> types.ModuleType:
    """Construct a stand-in for the part of ``pkg_resources`` that `xdesign` uses.

    Returns:
        A module providing ``get_distribution``, ``Distribution`` and
        ``DistributionNotFound``, implemented via :mod:`importlib.metadata`.
    """
    stub = types.ModuleType("pkg_resources")

    class DistributionNotFound(Exception):
        """The requested distribution is not installed."""

    class Distribution:
        """The attributes of an installed distribution used by `xdesign`."""

        def __init__(self, project_name: str, version: str):
            self.project_name = project_name
            self.key = project_name.lower()
            self.version = version

    def get_distribution(dist: Union[str, Distribution]) -> Distribution:
        """Look up an installed distribution by name."""
        name = dist.project_name if isinstance(dist, Distribution) else dist
        try:
            return Distribution(name, _version(name))
        except PackageNotFoundError as e:
            raise DistributionNotFound(f"The '{name}' distribution was not found") from e

    stub.DistributionNotFound = DistributionNotFound  # type: ignore
    stub.Distribution = Distribution  # type: ignore
    stub.get_distribution = get_distribution  # type: ignore
    return stub


# Not imported, since importing it on a setuptools that still has it would raise a
# deprecation warning, and leave it in sys.modules, to no purpose.
_stub = None if find_spec("pkg_resources") else _pkg_resources_stub()
if _stub is not None:
    sys.modules["pkg_resources"] = _stub

try:
    # E402 is unavoidable here: the stand-in above has to be in place before this
    # import, which is the entire purpose of this module.
    from xdesign import (  # type: ignore # noqa: E402
        Foam,
        SiemensStar,
        SimpleMaterial,
        Soil,
        UnitCircle,
        discrete_phantom,
    )
finally:
    if _stub is not None and sys.modules.get("pkg_resources") is _stub:
        del sys.modules["pkg_resources"]
    del _stub


__all__ = [
    "Foam",
    "SiemensStar",
    "SimpleMaterial",
    "Soil",
    "UnitCircle",
    "discrete_phantom",
]
