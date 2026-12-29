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
    ProxSubproblemSolver,
    LinearSubproblemSolver,
    MatrixSubproblemSolver,
)
from ._admmauxconv import (
    CircularConvolveSolver,
    CircularConvolve3DSolver,
)
from ._admm import ADMM
from ._mbadmmaux import (
    MultiBlockSubproblemSolver,
    GenericMultiBlockSubproblemSolver,
    LinearMultiBlockSubproblemSolver,
    MatrixMultiBlockSubproblemSolver,
)
from ._mbadmmauxconv import (
    MultiBlockCircularConvolveSolver,
    MultiBlockCircularConvolve3DSolver,
    MultiBlockFBlockCircularConvolveSolver,
    MultiBlockG0BlockCircularConvolveSolver,
)
from ._mbadmm import MultiBlockADMM
from ._consensusaux import (
    ConsensusSubproblemSolver,
    GenericConsensusSubproblemSolver,
    ProxConsensusSubproblemSolver,
    LinearConsensusSubproblemSolver,
)
from ._consensus import ConsensusADMM

__all__ = [
    "SubproblemSolver",
    "GenericSubproblemSolver",
    "ProxSubproblemSolver",
    "LinearSubproblemSolver",
    "MatrixSubproblemSolver",
    "CircularConvolveSolver",
    "CircularConvolve3DSolver",
    "ADMM",
    "MultiBlockSubproblemSolver",
    "GenericMultiBlockSubproblemSolver",
    "LinearMultiBlockSubproblemSolver",
    "MatrixMultiBlockSubproblemSolver",
    "MultiBlockCircularConvolveSolver",
    "MultiBlockCircularConvolve3DSolver",
    "MultiBlockFBlockCircularConvolveSolver",
    "MultiBlockG0BlockCircularConvolveSolver",
    "MultiBlockADMM",
    "ConsensusSubproblemSolver",
    "GenericConsensusSubproblemSolver",
    "ProxConsensusSubproblemSolver",
    "LinearConsensusSubproblemSolver",
    "ConsensusADMM",
]

# Imported items in __all__ appear to originate in top-level linop module
for name in __all__:
    getattr(sys.modules[__name__], name).__module__ = __name__
