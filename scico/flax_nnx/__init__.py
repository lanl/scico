# -*- coding: utf-8 -*-
# Copyright (C) 2025 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Neural network models implemented with Flax NNX.

This sub-package is a `Flax NNX <https://flax.readthedocs.io/en/latest/nnx_basics.html>`_
counterpart to :mod:`scico.flax`, which is implemented in the older Linen
API. It provides three families of models, each defined in its own
submodule:

`scico.flax_nnx` (this module)
    The convolutional network architectures :class:`~scico.flax_nnx.DnCNNNet`,
    :class:`~scico.flax_nnx.ResNet`, :class:`~scico.flax_nnx.ConvBNNet` and
    :class:`~scico.flax_nnx.UNet`, which, as in :mod:`scico.flax`, are
    typically used as denoisers or as other building blocks of imaging
    inverse problem solvers.

:mod:`.autoencoders`
    Autoencoders and variational autoencoders (VAEs), for learning a
    (optionally class-conditional) compressed representation of a data
    set and for generating new samples from it.

:mod:`.diffusion`
    Diffusion generative models, which generate new samples by iterative
    denoising, trained under one of three formulations: DDPM, continuous
    (SDE-based) score matching, or NCSN.

All of these models are plain :class:`~flax.nnx.Module` objects: once
constructed, a model is called directly, e.g. ``model(x)``, with no
separate ``apply`` step. Each is fit by :class:`.BasicFlaxNNXTrainer` or one
of its specialized subclasses (:class:`.FlaxNNXVAETrainer`,
:class:`.FlaxNNXDDPMTrainer`, :class:`.FlaxNNXScoreTrainer`,
:class:`.FlaxNNXNCSNTrainer`), each of which is constructed from a
dictionary of hyperparameters and a training (and, optionally, testing)
data set. A typical usage pattern is

.. code-block:: python

   model = DnCNNNet(depth=6, channels=1, rngs=nnx.Rngs(0))
   trainer = BasicFlaxNNXTrainer(config, model, train_ds, test_ds)
   stats = trainer.train()  # `model` is updated in place
   save_model(model, "model.pkl")

after which `model` is used directly, since it is a standard
:class:`~flax.nnx.Module`. See :mod:`.train` for the configuration and
training interface shared by all of these models, :mod:`.autoencoders`
and :mod:`.diffusion` for the specialized interfaces of those model
families, and :func:`.save_model`/:func:`.load_model` for persisting a
model's parameters independently of a trainer.

The models, autoencoders and diffusion models of this sub-package, and
the trainers used to fit them, are re-exported here so that they have a
public import path; the modules they are defined in are an implementation
detail.

|
"""

import sys

# isort: off
from ._models import ConvBNNet, DnCNNNet, ResNet, UNet
from .utils import load_model, save_model
from .autoencoders.autoencoders import Decoder  # noqa: F401
from .autoencoders.autoencoders import (
    AutoEncoder,
    ConvAutoEncoder,
    Encoder,
    MLPAutoEncoder,
)
from .autoencoders.varautoencoders import (
    VAE,
    ConvVarAutoEncoder,
    MLPVarAutoEncoder,
    VarEncoder,
)
from .autoencoders.trainer_vae import FlaxNNXVAETrainer
from .diffusion.models import ConditionalUNet
from .diffusion.trainer_ddpm import FlaxNNXDDPMTrainer
from .diffusion.trainer_score import FlaxNNXScoreTrainer
from .diffusion.trainer_score_ncsn import FlaxNNXNCSNTrainer
from .train.trainer import BasicFlaxNNXTrainer
from .train.typed_dict import ConfigDict

__all__ = [
    "ConvBNNet",
    "DnCNNNet",
    "ResNet",
    "UNet",
    "load_model",
    "save_model",
    "Encoder",
    "AutoEncoder",
    "MLPAutoEncoder",
    "ConvAutoEncoder",
    "VarEncoder",
    "VAE",
    "MLPVarAutoEncoder",
    "ConvVarAutoEncoder",
    "ConditionalUNet",
    "BasicFlaxNNXTrainer",
    "FlaxNNXVAETrainer",
    "FlaxNNXScoreTrainer",
    "FlaxNNXNCSNTrainer",
    "FlaxNNXDDPMTrainer",
    "ConfigDict",
]

# Decoder is imported above, so that it can be used in annotations, but is
# deliberately absent from __all__: it is an alias of Encoder, so listing it
# would have autosummary emit a second page rendering the same class.
#
# Imported items in __all__ appear to originate in the top-level flax_nnx
# module except ConfigDict, which is a TypedDict.
for name in __all__:
    if name != "ConfigDict":
        getattr(sys.modules[__name__], name).__module__ = __name__
