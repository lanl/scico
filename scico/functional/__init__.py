# -*- coding: utf-8 -*-
# Copyright (C) 2021-2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Functionals and functionals classes."""

import sys
from typing import TYPE_CHECKING, Any, List

# isort: off
from ._functional import (
    Functional,
    FunctionalSum,
    ComposedFunctional,
    ScaledFunctional,
    SeparableFunctional,
    ZeroFunctional,
)
from ._norm import (
    HuberNorm,
    L0Norm,
    L1Norm,
    SquaredL2Norm,
    L2Norm,
    L21Norm,
    NuclearNorm,
    L1MinusL2Norm,
)
from ._tvnorm import AnisotropicTVNorm, IsotropicTVNorm, TVNorm
from ._proxavg import ProximalAverage
from ._indicator import NonNegativeIndicator, L2BallIndicator, BoxIndicator
from ._dist import SetDistance, SquaredSetDistance

# Importing ._denoiser imports scico.denoiser, and with it the optional bm3d and
# bm4d packages, scico.flax (which imports orbax), and scico.flax_nnx. Together
# those dominate the cost of importing this module, and most uses never touch
# them, so these four functionals are resolved on first access instead.
_lazy = ("BM3D", "BM4D", "DnCNN", "CondUNetDenoiser")

if TYPE_CHECKING:
    # Not an import at run time; the __getattr__ below does that on first
    # access. Static analysis sees these as ordinary imports, which keeps their
    # real types, and keeps the module-level __getattr__ out of its view: were
    # one visible, mypy would accept any attribute of this module and so stop
    # reporting misspelled ones.
    from ._denoiser import BM3D, BM4D, DnCNN, CondUNetDenoiser

else:

    def __getattr__(name: str) -> Any:
        """Import the denoiser functionals on first access.

        Called only for names not already in the module dict, as specified
        by :pep:`562`.
        """
        if name in _lazy:
            from . import _denoiser

            obj = getattr(_denoiser, name)
            obj.__module__ = __name__
            globals()[name] = obj  # later accesses resolve directly, not via this function
            return obj
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AnisotropicTVNorm",
    "IsotropicTVNorm",
    "TVNorm",
    "Functional",
    "FunctionalSum",
    "ComposedFunctional",
    "ScaledFunctional",
    "SeparableFunctional",
    "ZeroFunctional",
    "HuberNorm",
    "L0Norm",
    "L1Norm",
    "SquaredL2Norm",
    "L2Norm",
    "L21Norm",
    "L1MinusL2Norm",
    "NonNegativeIndicator",
    "BoxIndicator",
    "NuclearNorm",
    "L2BallIndicator",
    "ProximalAverage",
    "SetDistance",
    "SquaredSetDistance",
    "BM3D",
    "BM4D",
    "DnCNN",
    "CondUNetDenoiser",
]

# Imported items in __all__ appear to originate in top-level functional module.
# The lazily resolved ones are necessarily skipped here, since getattr on them
# would import ._denoiser; __getattr__ sets their __module__ instead.
for name in __all__:
    if name not in _lazy:
        getattr(sys.modules[__name__], name).__module__ = __name__


def __dir__() -> List[str]:
    """List the module contents, including any not yet resolved."""
    return sorted(set(globals()) | set(_lazy))
