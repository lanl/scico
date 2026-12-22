# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Utilities for training Flax models under the NNX interface.

This submodule provides :class:`.BasicFlaxNNXTrainer`, the generic
training and evaluation loop used, directly or via a specialized
subclass defined in :mod:`~scico.flax_nnx.autoencoders` or
:mod:`~scico.flax_nnx.diffusion`, by every model in :mod:`scico.flax_nnx`.
A trainer is constructed from the `nnx.Module` to be trained, a training
(and, optionally, testing) data set of the form described by
:class:`~scico.flax_nnx.train.typed_dict.DataSetDict`, and a dictionary
of hyperparameters of the form described by
:class:`~scico.flax_nnx.train.typed_dict.ConfigDict`, of which only
`opt_type` (the Optax optimizer to use) is required; every other entry,
including the number of training epochs, the learning rate schedule,
logging and checkpointing, has a default. Calling its ``train`` method
runs the training loop, updating the model in place, and, if logging is
enabled, returns an :class:`~scico.diagnostics.IterationStats` object
recording training and evaluation metrics.

When checkpointing is enabled, training resumes from any existing
checkpoint in the checkpoint directory. Setting the `retrain` entry of
the hyperparameter dictionary forces training from scratch instead,
leaving that checkpoint untouched.

Training is data-parallel: each batch is sharded across the local
devices, and the model and optimizer state are replicated across them.
The remaining modules in this submodule are implementation details
supporting the trainer: data iterators (:mod:`.input_pipeline`), default
loss functions (:mod:`.losses`), optimizer construction (:mod:`.optax_utils`),
single-step training and evaluation functions (:mod:`.steps`), and
checkpointing (:mod:`.checkpoints`).
"""
