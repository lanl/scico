# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""ADMM solver and auxiliary classes."""

import sys

# isort: off
from ._admmaux import (
    SubproblemSolver,
    GenericSubproblemSolver,
    LinearSubproblemSolver,
    MatrixSubproblemSolver,
    AdaptivePenaltyParameter,
    ResidualBalancing,
)
from ._admmauxconv import (
    CircularConvolveSolver,
    CircularConvolve3DSolver,
    FBlockCircularConvolveSolver,
    G0BlockCircularConvolveSolver,
)
from ._admm import ADMM

__all__ = [
    "SubproblemSolver",
    "GenericSubproblemSolver",
    "LinearSubproblemSolver",
    "MatrixSubproblemSolver",
    "CircularConvolveSolver",
    "CircularConvolve3DSolver",
    "FBlockCircularConvolveSolver",
    "G0BlockCircularConvolveSolver",
    "AdaptivePenaltyParameter",
    "ResidualBalancing",
    "ADMM",
]

# Imported items in __all__ appear to originate in top-level linop module
for name in __all__:
    getattr(sys.modules[__name__], name).__module__ = __name__
