# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for :mod:`scico.linop`.

Each operator is benchmarked in forward application, adjoint application
and, where it is meaningful, application of the Gram operator
:math:`A^H A`, since the relative cost of the three is what determines
the cost of an iteration of most of the optimizers.
"""

from __future__ import annotations

import numpy as np

from scico import linop
from scico.linop import xray

from .common import BenchmarkBase, psf, random_array, sync


class Convolve(BenchmarkBase):
    """Non-circular convolution."""

    params = ([(256, 256), (512, 512)], [5, 15])
    param_names = ("shape", "ksize")

    def setup(self, shape, ksize):
        self.x = random_array(shape)
        self.A = linop.Convolve(h=psf(ksize), input_shape=shape)
        self.y = sync(self.A(self.x))
        self.G = self.A.gram_op
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)
        self.warmup(self.G, self.x)

    def time_forward(self, shape, ksize):
        sync(self.A(self.x))

    def time_adjoint(self, shape, ksize):
        sync(self.A.adj(self.y))

    def time_gram(self, shape, ksize):
        sync(self.G(self.x))


class CircularConvolve(BenchmarkBase):
    """Circular convolution, which is applied in the frequency domain."""

    params = ([(256, 256), (512, 512)], [5, 15])
    param_names = ("shape", "ksize")

    def setup(self, shape, ksize):
        self.x = random_array(shape)
        self.A = linop.CircularConvolve(h=psf(ksize), input_shape=shape, ndims=2)
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.x)
        self.G = self.A.gram_op
        self.warmup(self.G, self.x)

    def time_forward(self, shape, ksize):
        sync(self.A(self.x))

    def time_adjoint(self, shape, ksize):
        sync(self.A.adj(self.x))

    def time_gram(self, shape, ksize):
        sync(self.G(self.x))


class CircularConvolveConstruct(BenchmarkBase):
    """Construction of a circular convolution operator.

    Construction transforms the kernel, so unlike most operators it does
    non-trivial work before any application.
    """

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.h = psf(5)
        self.warmup(lambda: linop.CircularConvolve(h=self.h, input_shape=shape, ndims=2).h_dft)

    def time_construct(self, shape):
        sync(linop.CircularConvolve(h=self.h, input_shape=shape, ndims=2).h_dft)


class DFT(BenchmarkBase):
    """Discrete Fourier transform."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.DFT(input_shape=shape)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class FiniteDifference(BenchmarkBase):
    """Finite difference operator, as used for TV regularization.

    Benchmarked over both of the boundary treatments, since ``append``
    changes the output shape and hence the amount of work.
    """

    params = ([(256, 256), (512, 512)], [None, 0])
    param_names = ("shape", "append")

    def setup(self, shape, append):
        self.x = random_array(shape)
        self.A = linop.FiniteDifference(input_shape=shape, append=append)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape, append):
        sync(self.A(self.x))

    def time_adjoint(self, shape, append):
        sync(self.A.adj(self.y))


class SingleAxisFiniteDifference(BenchmarkBase):
    """Single-axis finite difference, which returns an array, not a BlockArray."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.SingleAxisFiniteDifference(input_shape=shape, axis=0, append=0)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class Diagonal(BenchmarkBase):
    """Diagonal operator; a lower bound on per-call operator overhead."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.Diagonal(random_array(shape, seed=1))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.x)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.x))


class Identity(BenchmarkBase):
    """Identity operator: pure framework overhead, with no arithmetic.

    This is the control for the other operator benchmarks. A regression
    here is a regression in :class:`.LinearOperator` dispatch rather than
    in any numerical kernel.
    """

    params = (
        [
            (256, 256),
        ],
    )
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.Identity(input_shape=shape)
        self.warmup(self.A, self.x)

    def time_forward(self, shape):
        sync(self.A(self.x))


class MatrixOperator(BenchmarkBase):
    """Dense matrix operator."""

    params = ([256, 512],)
    param_names = ("size",)

    def setup(self, size):
        self.x = random_array((size,))
        self.A = linop.MatrixOperator(random_array((size, size), seed=2))
        self.G = self.A.gram_op
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.x)
        self.warmup(self.G, self.x)

    def time_forward(self, size):
        sync(self.A(self.x))

    def time_adjoint(self, size):
        sync(self.A.adj(self.x))

    def time_gram(self, size):
        sync(self.G(self.x))


class Stack(BenchmarkBase):
    """Stacked operators, as used to express multi-term splittings."""

    params = ([(256, 256)], [2, 4])
    param_names = ("shape", "nops")

    def setup(self, shape, nops):
        self.x = random_array(shape)
        ops = [linop.FiniteDifference(input_shape=shape, append=0) for _ in range(nops)]
        self.A = linop.VerticalStack(ops)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape, nops):
        sync(self.A(self.x))

    def time_adjoint(self, shape, nops):
        sync(self.A.adj(self.y))


class Composition(BenchmarkBase):
    """Composition of two operators.

    Tracks whether composition stays close to the sum of its parts.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        C = linop.Convolve(h=psf(5), input_shape=shape)
        # Convolve defaults to a full convolution, so C expands the shape.
        D = linop.Diagonal(random_array(C.output_shape, seed=1))
        self.A = D @ C
        self.warmup(self.A, self.x)

    def time_forward(self, shape):
        sync(self.A(self.x))


class OperatorNorm(BenchmarkBase):
    """Operator norm estimation by power iteration.

    Unlike the benchmarks above this measures an iterative algorithm, so
    the iteration count is fixed to keep it comparable across commits.
    """

    params = ([(128, 128)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.A = linop.Convolve(h=psf(5), input_shape=shape)
        self.x0 = random_array(shape, seed=3)
        self.warmup(self._run)

    def _run(self):
        return linop.operator_norm(self.A, maxiter=20, key=None)

    def time_operator_norm(self, shape):
        sync(self._run())


class XRayTransform2D(BenchmarkBase):
    """Native, pure-jax 2D parallel-beam X-ray transform.

    Unlike the third-party projectors in :mod:`scico.linop.xray.astra`
    and :mod:`scico.linop.xray.svmbir`, this implementation has no
    optional dependency, so it is benchmarked directly, like the other
    operators in this module. :meth:`~.xray.XRayTransform2D.fbp` is
    included because it is the usual way of forming an initial solver
    estimate, and lazily caches a filter and a mask on first use, which
    the warm-up excludes from the timed region.
    """

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        n_projection = 45
        angles = np.linspace(0, np.pi, n_projection, endpoint=False)
        self.A = xray.XRayTransform2D(shape, angles)
        self.x = random_array(shape)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)
        self.warmup(self.A.fbp, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))

    def time_fbp(self, shape):
        sync(self.A.fbp(self.y))


class XRayTransform3D(BenchmarkBase):
    """Native, pure-jax 3D parallel-beam X-ray transform.

    Kept to a smaller volume than the 2D transform since cost grows with
    the cube of the side length rather than its square.
    """

    params = ([(64, 64, 64)],)
    param_names = ("shape",)

    def setup(self, shape):
        n_projection = 20
        det_shape = shape[:2]
        angles = np.linspace(0, np.pi, n_projection, endpoint=False)[:, None]
        matrices = xray.XRayTransform3D.matrices_from_euler_angles(shape, det_shape, "X", angles)
        self.A = xray.XRayTransform3D(shape, matrices, det_shape)
        self.x = random_array(shape)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class ProjectedGradient(BenchmarkBase):
    """Gradients projected onto a local coordinate system.

    :class:`.PolarGradient`, :class:`.CylindricalGradient` and
    :class:`.SphericalGradient` are not themselves new, but have not
    previously had benchmark coverage. The base
    :class:`~.linop.ProjectedGradient`, with no `coord` given, reduces to
    an ordinary multi-axis finite difference (compare
    :class:`FiniteDifference` above), and is included for comparison
    with the coordinate-projected operators.
    """

    params = (["ProjectedGradient", "PolarGradient", "CylindricalGradient", "SphericalGradient"],)
    param_names = ("operator",)

    #: PolarGradient only accepts 2D axes; the others need at least 3D input.
    _shape = {
        "ProjectedGradient": (64, 64, 64),
        "PolarGradient": (256, 256),
        "CylindricalGradient": (64, 64, 64),
        "SphericalGradient": (64, 64, 64),
    }

    def setup(self, name):
        shape = self._shape[name]
        self.A = getattr(linop, name)(input_shape=shape)
        self.x = random_array(shape)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, name):
        sync(self.A(self.x))

    def time_adjoint(self, name):
        sync(self.A.adj(self.y))


class Transpose(BenchmarkBase):
    """Axis transposition, constructed via :func:`.linop_from_function`."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.Transpose(shape, (1, 0))
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class Reshape(BenchmarkBase):
    """Reshape to a flat vector, constructed via :func:`.linop_from_function`."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.Reshape(shape, (-1,))
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class Pad(BenchmarkBase):
    """Zero padding, constructed via :func:`.linop_from_function`.

    :class:`Crop` below is its adjoint.
    """

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.Pad(shape, 4)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class Sum(BenchmarkBase):
    """Reduction along one axis, constructed via :func:`.linop_from_function`."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.Sum(shape, axis=0)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class Crop(BenchmarkBase):
    """Cropping, the adjoint of :class:`Pad` above, on a pre-padded input."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.crop = 4
        input_shape = tuple(n + 2 * self.crop for n in shape)
        self.x = random_array(input_shape)
        self.A = linop.Crop(self.crop, input_shape)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class Slice(BenchmarkBase):
    """Slicing to a sub-array, on the same padded input as :class:`Crop`."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        crop = 4
        input_shape = tuple(n + 2 * crop for n in shape)
        self.x = random_array(input_shape)
        idx = tuple(slice(crop, -crop) for _ in shape)
        self.A = linop.Slice(idx=idx, input_shape=input_shape)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class ScaledIdentity(BenchmarkBase):
    """Scaled identity operator; compare :class:`Identity` above."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.ScaledIdentity(2.0, input_shape=shape)
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.x)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.x))


class DiagonalStack(BenchmarkBase):
    """Diagonal stack of two :class:`.Diagonal` operators."""

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        ops = [
            linop.Diagonal(random_array(shape, seed=20)),
            linop.Diagonal(random_array(shape, seed=21)),
        ]
        self.A = linop.DiagonalStack(ops)
        self.x = random_array((2,) + shape, seed=22)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class DiagonalReplicated(BenchmarkBase):
    """A single :class:`.Diagonal` operator replicated over a leading axis.

    Replication is applied with :func:`jax.vmap` or :func:`jax.pmap`,
    chosen automatically, rather than by broadcasting, so it is not
    equivalent in cost to a correspondingly larger :class:`.Diagonal`.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        op = linop.Diagonal(random_array(shape, seed=23))
        self.A = linop.DiagonalReplicated(op, replicates=4, input_axis=0)
        self.x = random_array((4,) + shape, seed=24)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))
