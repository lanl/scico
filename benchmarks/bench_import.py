# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for import cost.

Import time is paid by every user of the package, including command line
tools and test runs, and it is easy to regress without noticing: adding a
module-level import of a heavy dependency to a widely imported module
costs nothing in any execution benchmark but is immediately visible here.

These use asv's ``timeraw`` mechanism, which runs each statement in a
fresh subprocess. That is essential rather than incidental: an ``import``
in the benchmark process would be a no-op after the first call, since the
module is already in :data:`sys.modules`.

Most of the absolute cost is :mod:`jax` rather than scico, so
:meth:`Import.timeraw_jax` is included as a baseline. The scico-specific
figure is the difference between the two, and it is that difference,
rather than either absolute number, that a scico change can move.

On the machine this suite was written on, ``import jax`` took about
0.79 s and ``import scico`` about 0.88 s, but ``import scico.optimize``
took about 2.18 s. The ``-X importtime`` breakdown attributes the
difference to :mod:`scico.denoiser`, which imports :mod:`bm3d` (about
0.72 s) and :mod:`bm4d` (about 0.56 s, mostly :mod:`scipy.signal`) at
module level inside a ``try`` block. :mod:`scico.functional` reaches it
through :mod:`scico.functional._denoiser`, and :mod:`scico.loss` and
:mod:`scico.optimize` reach it through :mod:`scico.functional`, so
importing any of them eagerly imports both denoiser packages.

That cost is therefore only incurred where ``bm3d`` and ``bm4d`` are
installed, since the ``try`` block tolerates their absence; both are
optional dependencies and neither is in ``requirements.txt``. Comparing
:meth:`Import.timeraw_scico_denoiser` against
:meth:`Import.timeraw_scico_numpy` isolates it.
"""

from __future__ import annotations


class Import:
    """Cost of importing scico and its subpackages, each in a fresh process."""

    #: A subprocess launch and interpreter start-up per sample make these
    #: much slower than the rest of the suite, so keep the counts low.
    number = 1
    repeat = 3
    rounds = 1
    timeout = 300.0

    def timeraw_jax(self):
        """Baseline: the cost of importing jax alone."""
        return "import jax"

    def timeraw_jax_numpy(self):
        """Baseline: jax plus its numpy interface."""
        return "import jax.numpy"

    def timeraw_scico(self):
        """The top-level package."""
        return "import scico"

    def timeraw_scico_numpy(self):
        return "import scico.numpy"

    def timeraw_scico_linop(self):
        return "import scico.linop"

    def timeraw_scico_functional(self):
        return "import scico.functional"

    def timeraw_scico_loss(self):
        return "import scico.loss"

    def timeraw_scico_optimize(self):
        return "import scico.optimize"

    def timeraw_scico_solver(self):
        return "import scico.solver"

    def timeraw_scico_denoiser(self):
        """Imports the optional bm3d and bm4d packages, where installed."""
        return "import scico.denoiser"

    def timeraw_scico_flax(self):
        """Pulls in flax, which is a substantial dependency in its own right."""
        return "import scico.flax"

    def timeraw_scico_all(self):
        """The set of subpackages a typical script imports."""
        return (
            "import scico.numpy, scico.linop, scico.functional, "
            "scico.loss, scico.optimize, scico.metric"
        )
