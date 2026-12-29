.. _optimizer:

Optimization Algorithms
=======================

ADMM
----

The Alternating Direction Method of Multipliers (ADMM)
:cite:`glowinski-1975-approximation` :cite:`gabay-1976-dual` is an
algorithm for minimizing problems of the form

.. math::
   :label: eq:admm_prob

   \argmin_{\mb{x}, \mb{z}} \; f(\mb{x}) + g(\mb{z}) \; \text{such that}
   \; \acute{A} \mb{x} + \acute{B} \mb{z} = \mb{c} \;,

where :math:`f` and :math:`g` are convex (but not necessarily smooth)
functionals, :math:`\acute{A}` and :math:`\acute{B}` are linear operators,
and :math:`\mb{c}` is a constant vector. (For a thorough introduction and
overview, see :cite:`boyd-2010-distributed`.)

The :mod:`scico.optimize` sub-package provides three ADMM solver
classes: :class:`.ADMM`, which solves :eq:`eq:admm_prob` directly for
general :math:`\acute{A}` and :math:`\acute{B}`; :class:`.MultiBlockADMM`,
which solves a specialization of :eq:`eq:admm_prob` in which :math:`g`
is separable into a sum over a set of linear-operator compositions; and
:class:`.ConsensusADMM`, which solves the general-form (also called
regularized) consensus specialization :cite:`boyd-2010-distributed`
(Sec. 7.1), in which :math:`f` is instead separable, each term
depending on its own local copy of (an operator applied to) :math:`x`.


Two-Block ADMM
^^^^^^^^^^^^^^

The SCICO two-block ADMM solver, :class:`.ADMM`, solves :eq:`eq:admm_prob`
directly, with :math:`A = \acute{A}` and :math:`B = \acute{B}` general
instances of :class:`.LinearOperator`, and :math:`\mb{c}` a general
constant. :math:`A` and :math:`B` both default to the identity operator
(:math:`B` to :math:`-1` times the identity) when not specified, and
:math:`\mb{c}` defaults to zero, recovering the simpler problem

.. math::
   \argmin_{\mb{x}, \mb{z}} \; f(\mb{x}) + g(\mb{z}) \; \text{such that}
   \; \mb{x} = \mb{z}

as a special case. The algorithm consists of the iterations

.. math::
   \begin{aligned}
   \mb{x}^{(k+1)} &= \argmin_{\mb{x}} \; f(\mb{x}) + \frac{\rho}{2}
   \norm{A \mb{x} + B \mb{z}^{(k)} - \mb{c} + \mb{u}^{(k)}}_2^2 \\
   \mb{z}^{(k+1)} &= \argmin_{\mb{z}} \; g(\mb{z}) + \frac{\rho}{2}
   \norm{\widehat{A \mb{x}}^{(k+1)} + B \mb{z} - \mb{c} +
   \mb{u}^{(k)}}_2^2 \\
   \mb{u}^{(k+1)} &=  \mb{u}^{(k)} + \widehat{A \mb{x}}^{(k+1)} + B
   \mb{z}^{(k+1)} - \mb{c} \;,
   \end{aligned}

where :math:`\widehat{A \mb{x}}^{(k+1)} = \alpha A \mb{x}^{(k+1)} -
(1 - \alpha) \left( B \mb{z}^{(k)} - \mb{c} \right)` is a relaxation of
:math:`A \mb{x}^{(k+1)}` with relaxation parameter :math:`\alpha`
(no relaxation for the default :math:`\alpha = 1`). Unlike
:class:`.MultiBlockADMM`, for which the :math:`\mb{z}`-update always
reduces to a call to :meth:`.Functional.prox` since its constraint
operator is implicitly the identity, a general :math:`B` means neither
the :math:`\mb{x}`- nor the :math:`\mb{z}`-update generally reduces to
a proximal operator evaluation: both are instead solved by an
attachable :class:`.SubproblemSolver` (see below), one instance per
update, since each has independent choice of :math:`A`/:math:`B` and is
otherwise the same kind of subproblem.


Subproblem Solvers
~~~~~~~~~~~~~~~~~~

Both the :math:`\mb{x}`- and the :math:`\mb{z}`-update of :class:`.ADMM`
are of the form

.. math::
   :label: eq:admm2_subprob

   \argmin_{\mb{u}} \; h(\mb{u}) + \frac{\rho}{2}
   \norm{D \mb{u} - \mb{v}}_2^2 \;,

for some functional :math:`h` and linear operator :math:`D` (:math:`h =
f`, :math:`D = A` for the :math:`\mb{x}`-update; :math:`h = g`,
:math:`D = B` for the :math:`\mb{z}`-update). The available solvers for
this problem, each usable for either update, are:

* :class:`.admm.GenericSubproblemSolver`

  This is the default subproblem solver whenever none of the solvers
  below apply, as it is applicable in all cases. It is only suitable
  for relatively small-scale problems as it makes use of
  :func:`.solver.minimize`, which wraps :func:`scipy.optimize.minimize`.

* :class:`.admm.ProxSubproblemSolver`

  This subproblem solver can be used when :math:`D` is a scaled identity
  operator (:class:`.ScaledIdentity`, which includes :class:`.Identity`
  as the unit-scale case), in which case :eq:`eq:admm2_subprob` reduces
  to a direct call to :meth:`.Functional.prox`. It is automatically
  selected whenever :math:`D` is a :class:`.ScaledIdentity`, including
  via the default choices of :math:`A` and :math:`B`.

* :class:`.admm.LinearSubproblemSolver`

  This subproblem solver can be used when :math:`h` takes the form
  :math:`\norm{\mb{A} \mb{u} - \mb{y}}^2_W`. It makes use of the
  conjugate gradient method, and is significantly more efficient than
  :class:`.admm.GenericSubproblemSolver` when it can be used.

* :class:`.admm.MatrixSubproblemSolver`

  This subproblem solver can be used when :math:`h` takes the form
  :math:`\norm{\mb{A} \mb{u} - \mb{y}}^2_W`, and :math:`A` and :math:`D`
  are diagonal (:class:`.Diagonal`) or matrix operators
  (:class:`.MatrixOperator`). It exploits a pre-computed matrix
  factorization for a significantly more efficient solution than
  conjugate gradient.

* :class:`.admm.CircularConvolveSolver` and :class:`.admm.CircularConvolve3DSolver`

  These subproblem solvers can be used when :math:`h` takes the form
  :math:`\norm{\mb{A} \mb{u} - \mb{y}}^2_W` and :math:`D` is circulant
  (i.e., diagonalized by the DFT). :math:`A` may itself be circulant, in
  which case the subproblem is solved directly in the DFT domain, or it
  may be block-circulant (i.e. an operator with blocks that are
  diagonalized by the DFT), in which case it is solved via the Woodbury
  matrix identity based approach of :cite:`wohlberg-2014-efficient`; the
  choice between these two cases is made automatically, depending on the
  structure of :math:`A`.


Multi-Block ADMM
^^^^^^^^^^^^^^^^

The SCICO multi-block ADMM solver, :class:`.MultiBlockADMM`, solves
problems of the form

.. math::
   \argmin_{\mb{x}} \; f(\mb{x}) + \sum_{i=1}^N g_i(C_i \mb{x}) \;,

where :math:`f` and the :math:`g_i` are instances of :class:`.Functional`,
and the :math:`C_i` are :class:`.LinearOperator`, by defining

.. math::
   g(\mb{z}) = \sum_{i=1}^N g_i(\mb{z}_i) \qquad \mb{z}_i = C_i \mb{x}

in :eq:`eq:admm_prob`, corresponding to defining

.. math::
  \acute{A} = \left( \begin{array}{c} C_0 \\ C_1 \\ C_2 \\
              \vdots \end{array} \right)  \quad
  \acute{B} = \left( \begin{array}{cccc}
              -I & 0 & 0 & \ldots \\
              0 & -I & 0 & \ldots \\
              0 &  0  & -I & \ldots \\
              \vdots & \vdots & \vdots & \ddots
              \end{array} \right) \quad
  \mb{z} = \left( \begin{array}{c} \mb{z}_0 \\ \mb{z}_1 \\ \mb{z}_2 \\
              \vdots \end{array} \right)  \quad
  \mb{c} = \left( \begin{array}{c} 0 \\ 0 \\ 0 \\
              \vdots \end{array} \right) \;.

In :class:`.MultiBlockADMM`, :math:`f` is a :class:`.Functional`, typically a
:class:`.Loss`, corresponding to the forward model of an imaging
problem, and the :math:`g_i` are :class:`.Functional`, typically
corresponding to a regularization term or constraint. Each of the
:math:`g_i` must have a proximal operator defined. The zero function,
:math:`f = 0`, can be specified by setting :math:`f` to an instance of
:class:`.ZeroFunctional`.


Subproblem Solvers
~~~~~~~~~~~~~~~~~~

The most computational expensive component of the ADMM iterations is typically
the :math:`\mb{x}`-update,

.. math::
   :label: eq:admm_x_step

   \argmin_{\mb{x}} \; f(\mb{x}) + \sum_i \frac{\rho_i}{2}
   \norm{\mb{z}^{(k)}_i - \mb{u}^{(k)}_i - C_i \mb{x}}_2^2 \;.


The available solvers for this problem are:

* :class:`.admm.GenericMultiBlockSubproblemSolver`

  This is the default subproblem solver as it is applicable in all cases. It
  it is only suitable for relatively small-scale problems as it makes use of
  :func:`.solver.minimize`, which wraps :func:`scipy.optimize.minimize`.

* :class:`.admm.LinearMultiBlockSubproblemSolver`

  This subproblem solver can be used when :math:`f` takes the form
  :math:`\norm{\mb{A} \mb{x} - \mb{y}}^2_W`. It makes use of the conjugate
  gradient method, and is significantly more efficient than
  :class:`.admm.GenericMultiBlockSubproblemSolver` when it can be used.

* :class:`.admm.MatrixMultiBlockSubproblemSolver`

  This subproblem solver can be used when :math:`f` takes the form
  :math:`\norm{\mb{A} \mb{x} - \mb{y}}^2_W`, and :math:`A` and all of the
  :math:`C_i` are diagonal (:class:`.Diagonal`) or matrix operators
  (:class:`MatrixOperator`). It exploits a pre-computed matrix factorization
  for a significantly more efficient solution than conjugate gradient.

* :class:`.admm.MultiBlockCircularConvolveSolver`

  This subproblem solver can be used when :math:`f` takes the form
  :math:`\norm{\mb{A} \mb{x} - \mb{y}}^2_W` and :math:`\mb{A}` and all
  the :math:`C_i` s are circulant (i.e., diagonalized by the DFT).

* :class:`.admm.MultiBlockFBlockCircularConvolveSolver` and :class:`.admm.MultiBlockG0BlockCircularConvolveSolver`

  These subproblem solvers can be used when the primary linear operator
  is block-circulant (i.e. an operator with blocks that are diagonalied
  by the DFT).


For more details of these solvers and how to specify them, see the API
reference page for :mod:`scico.optimize.admm`.


Consensus ADMM
^^^^^^^^^^^^^^

The SCICO consensus ADMM solver, :class:`.ConsensusADMM`, solves
problems of the form

.. math::
   \argmin_{\mb{x}_1,\dots,\mb{x}_N,\,\mb{z}} \; \sum_{i=1}^N
   f_i(\mb{x}_i) + g(\mb{z}) \; \text{such that}\; \mb{x}_i = B_i
   \mb{z} \;\; (i = 1, \dots, N) \;,

where the :math:`f_i` and :math:`g` are instances of
:class:`.Functional`, and the :math:`B_i` are instances of
:class:`.LinearOperator`. This is the general-form (also called
regularized) consensus problem; plain consensus, in which every local
variable :math:`\mb{x}_i` is constrained to equal a single shared
global variable, is the special case in which every :math:`B_i` is an
instance of :class:`.Identity` and :math:`g` is an instance of
:class:`.ZeroFunctional`.

Unlike :class:`.MultiBlockADMM`'s :math:`\mb{x}`-update, and
:class:`.ADMM`'s :math:`\mb{x}`- and :math:`\mb{z}`-updates, the
:math:`\mb{x}_i`-updates of :class:`.ConsensusADMM` always reduce to a
direct, independent-per-block call to :meth:`.Functional.prox` (there
being no operator to invert on that side of the splitting). The
:math:`\mb{z}`-update,

.. math::
   \argmin_{\mb{z}} \; g(\mb{z}) + \sum_{i=1}^N \frac{\rho_i}{2}
   \norm{B_i \mb{z} - \mb{v}_i}_2^2 \;,

is of exactly the same form as :eq:`eq:admm_x_step` (:math:`g` playing
the role of :math:`f`, and the :math:`B_i` playing the role of the
:math:`C_i`), and is solved by an attachable
:class:`.ConsensusSubproblemSolver`. The available solvers for this
problem are:

* :class:`.admm.GenericConsensusSubproblemSolver`

  This is the default subproblem solver as it is applicable in all
  cases. It is only suitable for relatively small-scale problems as it
  makes use of :func:`.solver.minimize`, which wraps
  :func:`scipy.optimize.minimize`.

* :class:`.admm.ProxConsensusSubproblemSolver`

  This subproblem solver can be used when every :math:`B_i` is a scaled
  identity operator (:class:`.ScaledIdentity`, which includes
  :class:`.Identity` as the unit-scale case), in which case the
  :math:`\mb{z}`-update reduces to a direct call to
  :meth:`.Functional.prox`.

* :class:`.admm.LinearConsensusSubproblemSolver`

  This subproblem solver can be used when :math:`g` takes the form
  :math:`\norm{\mb{A} \mb{z} - \mb{y}}^2_W` (or is an instance of
  :class:`.ZeroFunctional`). It makes use of the conjugate gradient
  method, and is significantly more efficient than
  :class:`.admm.GenericConsensusSubproblemSolver` when it can be used.

Matrix- and DFT-domain solvers for the :math:`\mb{z}`-update, analogous
to :class:`.admm.MatrixMultiBlockSubproblemSolver` and
:class:`.admm.MultiBlockCircularConvolveSolver`, are not yet available.

For more details of these solvers and how to specify them, see the API
reference page for :mod:`scico.optimize.admm`.


Proximal ADMM
-------------

Proximal ADMM :cite:`deng-2015-global` is an algorithm for solving
problems of the form

.. math::

   \argmin_{\mb{x}} \; f(\mb{x}) + g(\mb{z}) \;
   \text{such that}\; A \mb{x} + B \mb{z} = \mb{c} \;,

where :math:`f` and :math:`g` are are convex (but not necessarily
smooth) functionals and :math:`A` and :math:`B` are linear
operators. Although convergence per iteration is typically somewhat
worse than that of ADMM, the iterations can be much cheaper than that
of ADMM, giving Proximal ADMM competitive time convergence
performance.

The SCICO Proximal ADMM solver, :class:`.ProximalADMM`, requires
:math:`f` and :math:`g` to be instances of :class:`.Functional`, and
to have a proximal operator defined (:meth:`.Functional.prox`), and
:math:`A` and :math:`B` are required to be an instance of
:class:`.LinearOperator`.


Non-Linear Proximal ADMM
------------------------

Non-Linear Proximal ADMM :cite:`benning-2016-preconditioned` is an
algorithm for solving problems of the form

.. math::
   \argmin_{\mb{x}} \; f(\mb{x}) + g(\mb{z}) \;
   \text{such that}\; H(\mb{x}, \mb{z}) = 0 \;,

where :math:`f` and :math:`g` are are convex (but not necessarily
smooth) functionals and :math:`H` is a function of two vector variables.

The SCICO Non-Linear Proximal ADMM solver, :class:`.NonLinearPADMM`, requires
:math:`f` and :math:`g` to be instances of :class:`.Functional`, and
to have a proximal operator defined (:meth:`.Functional.prox`), and
:math:`H` is required to be an instance of :class:`.Function`.



Linearized ADMM
---------------

Linearized ADMM :cite:`yang-2012-linearized`
:cite:`parikh-2014-proximal` (Sec. 4.4.2) is an algorithm for solving
problems of the form

.. math::
   \argmin_{\mb{x}} \; f(\mb{x}) + g(C \mb{x}) \;,

where :math:`f` and :math:`g` are are convex (but not necessarily
smooth) functionals. Although convergence per iteration is typically
significantly worse than that of ADMM, the :math:`\mb{x}`-update, can
be much cheaper than that of ADMM, giving Linearized ADMM competitive
time convergence performance.

The SCICO Linearized ADMM solver, :class:`.LinearizedADMM`,
requires :math:`f` and :math:`g` to be instances of :class:`.Functional`,
and to have a proximal operator defined (:meth:`.Functional.prox`), and
:math:`C` is required to be an instance of :class:`.LinearOperator`.



PDHG
----

The Primal–Dual Hybrid Gradient (PDHG) algorithm
:cite:`esser-2010-general` :cite:`chambolle-2010-firstorder`
:cite:`pock-2011-diagonal` solves problems of the form

.. math::
   \argmin_{\mb{x}} \; f(\mb{x}) + g(C \mb{x}) \;,

where :math:`f` and :math:`g` are are convex (but not necessarily smooth)
functionals. The algorithm has similar advantages over ADMM to those of Linearized ADMM, but typically exhibits better convergence properties.

The SCICO PDHG solver, :class:`.PDHG`,
requires :math:`f` and :math:`g` to be instances of :class:`.Functional`,
and to have a proximal operator defined (:meth:`.Functional.prox`), and
:math:`C` is required to be an instance of :class:`.Operator` or :class:`.LinearOperator`.



PGM
---

The Proximal Gradient Method (PGM) :cite:`daubechies-2004-iterative`
:cite:`beck-2010-gradient` and Accelerated Proximal Gradient Method
(AcceleratedPGM) :cite:`beck-2009-fast` are algorithms for minimizing
problems of the form

.. math::
   \argmin_{\mb{x}} f(\mb{x}) + g(\mb{x}) \;,

where :math:`g` is convex and :math:`f` is smooth and convex. The
corresponding SCICO solvers are :class:`.PGM` and :class:`.AcceleratedPGM`
respectively. In most cases :class:`.AcceleratedPGM` is expected to provide
faster convergence. In both of these classes, :math:`f` and :math:`g` are
both of type :class:`.Functional`, where :math:`f` must be differentiable,
and :math:`g` must have a proximal operator defined.

While ADMM provides significantly more flexibility than PGM, and often
converges faster, the latter is preferred when solving the ADMM
:math:`\mb{x}`-step is very computationally expensive, such as in the case of
:math:`f(\mb{x}) = \norm{\mb{A} \mb{x} - \mb{y}}^2_W` where :math:`A` is
large and does not have any special structure that would allow an efficient
solution of :eq:`eq:admm_x_step`.



Step Size Options
^^^^^^^^^^^^^^^^^

The step size (usually referred to in terms of its reciprocal,
:math:`L`) for the gradient descent in :class:`PGM` can be adapted via
Barzilai-Borwein methods (also called spectral methods) and iterative
line search methods.

The available step size policy classes are:

* :class:`.BBStepSize`

  This implements the step size adaptation based on the Barzilai-Borwein
  method :cite:`barzilai-1988-stepsize`. The step size :math:`\alpha` is
  estimated as

  .. math::
     \mb{\Delta x} = \mb{x}_k - \mb{x}_{k-1} \; \\
     \mb{\Delta g} = \nabla f(\mb{x}_k) - \nabla f (\mb{x}_{k-1}) \; \\
     \alpha = \frac{\mb{\Delta x}^T \mb{\Delta g}}{\mb{\Delta g}^T
     \mb{\Delta g}} \;.

  Since the PGM solver uses the reciprocal of the step size, the value
  :math:`L = 1 / \alpha` is returned.


* :class:`.AdaptiveBBStepSize`

  This implements the adaptive Barzilai-Borwein method as introduced in
  :cite:`zhou-2006-adaptive`. The adaptive step size rule computes

  .. math::
     \mb{\Delta x} = \mb{x}_k - \mb{x}_{k-1} \; \\
     \mb{\Delta g} = \nabla f(\mb{x}_k) - \nabla f (\mb{x}_{k-1}) \; \\
     \alpha^{\mathrm{BB1}} = \frac{\mb{\Delta x}^T \mb{\Delta x}}
     {\mb{\Delta x}^T \mb{\Delta g}} \; \\
     \alpha^{\mathrm{BB2}} = \frac{\mb{\Delta x}^T \mb{\Delta g}}
     {\mb{\Delta g}^T \mb{\Delta g}} \;.

  The determination of the new step size is made via the rule

  .. math::
     \alpha = \left\{ \begin{array}{ll} \alpha^{\mathrm{BB2}}  &
     \mathrm{~if~} \alpha^{\mathrm{BB2}} / \alpha^{\mathrm{BB1}}
     < \kappa \; \\
     \alpha^{\mathrm{BB1}}  & \mathrm{~otherwise} \end{array}
     \right . \;,

  with :math:`\kappa \in (0, 1)`.

  Since the PGM solver uses the reciprocal of the step size, the value
  :math:`L = 1 / \alpha` is returned.


* :class:`.LineSearchStepSize`

  This implements the line search strategy described in :cite:`beck-2009-fast`.
  This strategy estimates :math:`L` such that
  :math:`f(\mb{x}) \leq \hat{f}_{L}(\mb{x})` is satisfied with
  :math:`\hat{f}_{L}` a quadratic approximation to :math:`f` defined as

  .. math::
     \hat{f}_{L}(\mb{x}, \mb{y}) = f(\mb{y}) + \nabla f(\mb{y})^H
     (\mb{x} - \mb{y}) + \frac{L}{2} \left\| \mb{x} - \mb{y}
     \right\|_2^2 \;,

  with :math:`\mb{x}` the potential new update and :math:`\mb{y}` the
  current solution or current extrapolation (if using :class:`.AcceleratedPGM`).


* :class:`.RobustLineSearchStepSize`

  This implements the robust line search strategy described in
  :cite:`florea-2017-robust`. This strategy estimates :math:`L` such that
  :math:`f(\mb{x}) \leq \hat{f}_{L}(\mb{x})` is satisfied with
  :math:`\hat{f}_{L}` a quadratic approximation to :math:`f` defined as

  .. math::
     \hat{f}_{L}(\mb{x}, \mb{y}) = f(\mb{y}) + \nabla f(\mb{y})^H
     (\mb{x} - \mb{y}) + \frac{L}{2} \left\| \mb{x} - \mb{y} \right\|_2^2 \;,

  with :math:`\mb{x}` the potential new update and :math:`\mb{y}` the
  auxiliary extrapolation state. Note that this should only be used
  with :class:`.AcceleratedPGM`.


For more details of these step size managers and how to specify them, see
the API reference page for :mod:`scico.optimize.pgm`.
