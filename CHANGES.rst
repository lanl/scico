===================
SCICO Release Notes
===================

Version 0.0.8   (unreleased)
----------------------------

• New class ``optimize.ADMM``, solving the general two-block problem
  ``argmin_{x,z} f(x) + g(z)`` subject to ``A x + B z = c``, as a
  sibling to the existing ``optimize.MultiBlockADMM``. Includes new
  subproblem solvers ``optimize.admm.GenericSubproblemSolver``,
  ``optimize.admm.ProxSubproblemSolver``, and
  ``optimize.admm.LinearSubproblemSolver``.
• Remove support for setting ``f = None`` in ``optimize.MultiBlockADMM``;
  use ``f = functional.ZeroFunctional()`` instead.
• Add ``optimize.admm.MatrixSubproblemSolver`` and
  ``optimize.admm.CircularConvolveSolver``/``optimize.admm.CircularConvolve3DSolver``
  subproblem solvers for ``optimize.ADMM``.
• New class ``optimize.ConsensusADMM``, solving the general-form
  (regularized) consensus problem
  ``argmin_{x_1,...,x_N,z} sum_i f_i(x_i) + g(z)`` subject to
  ``x_i = B_i z``, with
  ``optimize.admm.GenericConsensusSubproblemSolver``,
  ``optimize.admm.ProxConsensusSubproblemSolver``, and
  ``optimize.admm.LinearConsensusSubproblemSolver`` subproblem solvers.
• New example script ``ct_tv_consensus_admm.py`` demonstrating
  distributed sparse-view CT reconstruction via ``optimize.ConsensusADMM``.
• New example script ``video_rpca_admm_separable.py``, a companion to
  ``video_rpca_admm.py`` solving the same Robust PCA problem via the new
  two-block ``optimize.ADMM`` class and ``functional.SeparableFunctional``.
• Convert 19 example scripts from ``optimize.MultiBlockADMM`` to the
  simpler two-block ``optimize.ADMM`` class where the latter suffices,
  avoiding the implication that the multi-block form is required even
  when solving a problem with only two terms.
• Convert ``sparsecode_conv_admm.py`` from ``optimize.MultiBlockADMM``
  to the simpler two-block ``optimize.ADMM`` class, using the new
  ``optimize.admm.CircularConvolveSolver`` in place of
  ``optimize.admm.MultiBlockFBlockCircularConvolveSolver``.
• New example script ``deconv_circ_tv_admm_simple.py``, a companion to
  ``deconv_circ_tv_admm.py`` solving the same problem via the two-block
  ``optimize.ADMM`` class and ``optimize.admm.CircularConvolveSolver``
  instead of ``optimize.MultiBlockADMM``.
• Fix example script ``deconv_microscopy_tv_admm_shard.py``, which could
  hang or crash with an out-of-memory error on GPUs with limited memory,
  by automatically disabling memory preallocation by JAX's default
  allocator on such GPUs.
• Fix ``linop.MatrixOperator``, which did not retain the ``input_cols``
  parameter in operators derived from one constructed with it (e.g. via
  ``.T``, ``.H``, ``.conj()``, ``.gram_op``, or arithmetic operations).
• Fix arithmetic operations on ``linop.CircularConvolve`` and
  ``linop.CircularConvolve3D``, which discarded the imaginary part of
  the output of the derived operator when a real input was combined with
  a complex filter or a complex scalar.
• Fix adjoint of ``linop.CircularConvolve`` when a singleton axis of the
  input is broadcast against multiple filters.
• Fix ``solver.MatrixATADSolver``, which added a ``D`` with a 0D
  diagonal (e.g. an ``Identity``) to every entry of :math:`A^T W A`
  rather than to its diagonal when :math:`A` has at least as many rows
  as columns, and which failed for such a ``D`` with a matrix right hand
  side. Also fix ``MatrixATADSolver.accuracy``, which failed for a 0D
  ``W`` (e.g. an ``Identity``) regardless of right hand side shape. These
  gave wrong solutions, or raised exceptions, in
  ``optimize.admm.MatrixSubproblemSolver`` when the ``C_i`` (or the loss
  weighting) are ``Identity`` (or scalar ``Diagonal``) operators.
• Computational improvement in ``linop.xray.XRayTransform3D``.
• Computational improvement in ``functional.Functional.grad``, which
  particularly benefits the ``optimize.PGM`` and
  ``optimize.AcceleratedPGM`` solvers.
• Substantially reduced import time of ``functional`` and ``optimize`` by
  deferring the import of the optional ``bm3d`` and ``bm4d`` packages, and
  of ``flax``, until one of ``functional.BM3D``, ``functional.BM4D`` or
  ``functional.DnCNN`` is first used.
• Enable certain parameters of array creation functions to trigger
  ``BlockArray`` creation when they receive lists (currently ``device``).
• New interface to ASTRA Toolbox cone beam X-ray projectors.
• New functional ``functional.BoxIndicator``.
• New functions supporting computed laminography reconstructions.
• Module ``scico.plot`` deprecated.
• Require ``komplot`` version 0.0.5 or later, and update usage examples.
• New module ``scico.xdesign`` providing access to the phantom generators
  of the ``xdesign`` package, which cannot otherwise be imported with
  ``setuptools`` 82.0.0 or later. The usage examples and
  ``flax.examples`` now obtain those components from this module.
• Support ``jaxlib`` and ``jax`` versions 0.8.0 to 0.12.2.
• Support ``flax`` versions 0.8.0 to 0.12.12.
• Add limited support for sharded arrays.
• Data acquisition functions ``volume_read``, ``epfl_deconv_data``,
  ``get_epfl_deconv_data``, ``ucb_diffusercam_data`` and
  ``get_ucb_diffusercam_data`` moved from module ``scico.examples`` to
  module ``scico.data``.
• Cache example script training data in a directory determined by the
  parameters with which it was generated, so that a change of any of
  those parameters results in generation of new data rather than an
  error or use of data that does not match the request. Data cached by
  earlier versions is no longer read, and may be deleted.
• New functions ``flax.examples.list_data_cache`` and
  ``flax.examples.clear_data_cache`` for inspecting and deleting cached
  example script training data.
• Generate exactly as many example script training images as requested,
  rather than reducing the number to a multiple of the device count after
  generating it.
• Determine each generated example script training image by its own index
  in the generated data stream, so that its content depends neither on how
  many images are generated with it nor on the resources of the host on
  which they are generated.
• Cache example script training data as a single pool of images from which
  the training and testing partitions are selected on loading, so that the
  content of each partition depends only on the number of images requested
  for it, and a request for more images than the cache holds generates
  only those missing from it.
• Change parameters `nimg` of ``flax.examples.generate_ct_data`` and
  ``flax.examples.generate_blur_data``, and `nimg` of
  ``flax.examples.distributed_data_generation``, to `indices`, specifying
  the indices of the images to generate rather than their number.
• Add ``retrain`` option to ``flax.BasicFlaxTrainer`` for forcing a full
  training run even when a completed checkpoint already exists in
  ``workdir``, together with ``flax.examples.retrain_requested``, which
  example scripts use to request this via the ``SCICO_ML_RETRAIN``
  environment variable, so that a notebook regenerated from such a
  script includes the training run details rather than silently reusing
  a previous result.
• Extensive type annotation additions and corrections, with stricter
  ``mypy`` and ``flake8`` checking in CI, the former now configured in
  ``pyproject.toml``.
• Increase minimum supported Python version to 3.11.
• Improve consistency of inline markup in docstrings and documentation.
• Fix the shapes of the operators derived from a ``linop.Diagonal``
  constructed with an ``input_shape`` differing from the shape of its
  diagonal, which previously reverted to the shape of the diagonal, so
  that the derived operators raised an error when applied to an array
  accepted by the operator from which they were derived. A ``diagonal``
  that broadcasts against ``input_shape`` to a larger shape is no longer
  accepted, since the resulting operator is not diagonal.
• Fix ``linop.Diagonal.norm``, which computed a norm of the diagonal
  array rather than of the matrix represented by the operator, and
  therefore returned the wrong value for ``ord`` of ``"fro"`` or
  ``"nuc"`` whenever the operator was constructed with an
  ``input_shape`` differing from the shape of its diagonal. It also
  returned a ``BlockArray`` rather than a scalar for a ``BlockArray``
  diagonal and an ``ord`` of ``±inf``, ``±1`` or ``±2``, as did
  ``linop.ScaledIdentity.norm`` for a nested ``input_shape``.
• Fix ``flax.examples`` BSDS500 data loader, which failed to re-download
  the data when a cache directory created by a previous, incomplete
  download attempt was present but did not contain the expected data
  file. Also make the ``.npz`` files written by this and other example
  data downloaders immune to corruption by an interrupted write.
• Fix ``linop.xray.astra`` classes, which raised a ``ValueError`` on a
  CUDA GPU host when the ASTRA toolbox internals required a writable
  buffer, by reverting the read-only, zero-copy host array views
  introduced in #723 back to array copies. Also fix an example script
  that accessed a private, unexported ``linop.xray.astra`` function.
• Fix ``functional.Functional.grad``, which could return a result with
  an incorrect, unusable array sharding when the functional depends on
  a sharded ``LinearOperator`` implemented via a host callback, such as
  ``linop.xray.astra.XRayTransform3D``.
• Various bug fixes and minor improvements.



Version 0.0.7   (2025-12-09)
----------------------------

• New module ``scico.trace`` for tracing function/method calls.
• New generic functional ``functional.ComposedFunctional`` representing
  a functional composed with an orthogonal linear operator.
• New optimizer methods ``save_state`` and ``load_state`` supporting
  algorithm state checkpointing.
• New classes for creating a volume from an image by symmetry, and
  for cone beam X-ray transform of a cylindrically symmetric object
  in module ``linop.xray.symcone``.
• New utility functions for CT reconstruction preprocessing added in
  module ``linop.xray``.
• Moved ``linop.abel`` module to ``linop.xray.abel``.
• Make ``orbax-checkpoint`` dependency optional due to absence of recent
  conda-forge packages.
• Support ``jaxlib`` and ``jax`` versions 0.5.0 to 0.8.1.
• Support ``flax`` versions 0.8.0 to 0.12.0.



Version 0.0.6   (2024-10-25)
----------------------------

• Significant changes to ``linop.xray.astra`` API.
• Rename integrated 2D X-ray transform class to
  ``linop.xray.XRayTransform2D`` and add filtered back projection method
  ``fbp``.
• New integrated 3D X-ray transform via ``linop.xray.XRayTransform3D``.
• New functional ``functional.IsotropicTVNorm`` and faster implementation
  of ``functional.AnisotropicTVNorm``.
• New linear operators ``linop.ProjectedGradient``, ``linop.PolarGradient``,
  ``linop.CylindricalGradient``, and ``linop.SphericalGradient``.
• Rename ``scico.numpy.util.parse_axes`` to
  ``scico.numpy.util.normalize_axes``.
• Rename ``scico.flax.save_weights`` and ``scico.flax.load_weights`` to
  ``scico.flax.save_variables`` and ``scico.flax.load_variables``
  respectively.
• Support ``jaxlib`` and ``jax`` versions 0.4.13 to 0.4.35.
• Support ``flax`` versions 0.8.0 to 0.10.0.



Version 0.0.5   (2023-12-18)
----------------------------

• New functionals ``functional.AnisotropicTVNorm`` and
  ``functional.ProximalAverage`` with proximal operator approximations.
• New integrated Radon/X-ray transform ``linop.XRayTransform``.
• New operators ``operator.DiagonalStack`` and ``operator.VerticalStack``.
• Rename modules ``radon_astra`` and ``radon_svmbir`` to ``xray.astra`` and
  ``xray.svmbir`` respectively, and rename ``TomographicProjector`` classes
  to ``XRayTransform``.
• Rename ``AbelProjector`` to ``AbelTransform``.
• Rename ``solver.ATADSolver`` to ``solver.MatrixATADSolver``.
• Rename some ``__init__`` parameters of ``linop.DiagonalStack`` and
  ``linop.VerticalStack``.
• Support ``jaxlib`` and ``jax`` versions 0.4.3 to 0.4.23.
• Support ``flax`` versions up to 0.7.5.
• Use ``orbax`` for checkpointing ``flax`` models.



Version 0.0.4   (2023-08-03)
----------------------------

• Add new ``Function`` class for representing array-to-array mappings with
  more than one input.
• Add new methods and a function for computing Jacobian-vector products for
  ``Operator`` objects.
• Add new proximal ADMM solvers.
• Add new ADMM subproblem solvers for problems involving a sum-of-convolutions
  operator.
• Extend support for other ML models including UNet, ODP and MoDL.
• Add functionality for training Flax-based ML models and for data generation.
• Enable diagnostics for ML training loops.
• Support ``jaxlib`` and ``jax`` versions 0.4.3 to 0.4.14.
• Change required packages and version numbers, including more recent version
  for ``flax``.
• Drop support for Python 3.7.
• Add support for 3D tomographic projection with the ASTRA Toolbox.



Version 0.0.3   (2022-09-21)
----------------------------

• Change required packages and version numbers, including more recent version
  requirements for ``numpy``, ``scipy``, ``svmbir``, and ``ray``.
• Package ``bm4d`` removed from main requirements list due to issue #342.
• Support ``jaxlib`` versions 0.3.0 to 0.3.15 and ``jax`` versions
  0.3.0 to 0.3.17.
• Rename linear operators in ``radon_astra`` and ``radon_svmbir`` modules
  to ``TomographicProjector``.
• Add support for fan beam CT in ``radon_svmbir`` module.
• Add function ``linop.linop_from_function`` for constructing linear
  operators from functions.
• Enable addition operator for functionals.
• Completely new implementation of ``BlockArray`` class.
• Additional solvers in ``scico.solver``.
• New Huber norm (``HuberNorm``) and set distance functionals (``SetDistance``
  and ``SquaredSetDistance``).
• New loss functions ``loss.SquaredL2AbsLoss`` and
  ``loss.SquaredL2SquaredAbsLoss`` for phase retrieval problems.
• Add interface to BM4D denoiser.
• Change interfaces of ``linop.FiniteDifference`` and ``linop.DFT``.
• Change filenames of some example scripts (and corresponding notebooks).
• Add support for Python 3.7.
• New ``DiagonalStack`` linear operator.
• Add support for non-linear operators to ``optimize.PDHG`` optimizer class.
• Various bug fixes.



Version 0.0.2   (2022-02-14)
----------------------------

• Additional optimization algorithms: Linearized ADMM and PDHG.
• Additional Abel transform and array slicing linear operators.
• Additional nuclear norm functional.
• New module ``scico.ray.tune`` providing a simplified interface to Ray Tune.
• Move optimization algorithms into ``optimize`` subpackage.
• Additional iteration stats columns for iterative ADMM subproblem solvers.
• Renamed "Primal Rsdl" to "Prml Rsdl" in displayed iteration stats.
• Move some functions from ``util`` and ``math`` modules to new ``array``
  module.
• Bump pinned ``jaxlib`` and ``jax`` versions to 0.3.0.


Version 0.0.1   (2021-11-24)
----------------------------

• Initial release.
