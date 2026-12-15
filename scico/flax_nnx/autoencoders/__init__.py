# -*- coding: utf-8 -*-
# Copyright (C) 2025 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Neural networks for autoencoder models.

Two kinds of autoencoder are provided, both built by composing an encoder
and a decoder that share a common latent-space interface:

:class:`.AutoEncoder`
    A plain autoencoder, mapping an input deterministically to a latent
    representation and back. It is rarely constructed directly from an
    :class:`.Encoder`/:class:`.Decoder` pair; instead, :func:`.MLPAutoEncoder`
    or :func:`.ConvAutoEncoder` build a matching pair of dense (MLP) or
    convolutional (CNN) layers respectively, and wrap them in an
    :class:`.AutoEncoder`.

:class:`.VAE`
    A variational autoencoder (VAE) :cite:`kingma-2014-autoencoding`,
    mapping an input to the mean and log variance of a Gaussian
    distribution over the latent space (via a :class:`.VarEncoder`),
    sampling from that distribution, and decoding the sample. Built by
    :func:`.MLPVarAutoEncoder` or :func:`.ConvVarAutoEncoder`. Passing
    `conditional=True` to either adds a :class:`.Conditioner`, so that
    decoding (and hence generation) can be conditioned on a property of
    the input, such as its class.

Both kinds of model are fit with a training set of the form expected by
:class:`~scico.flax_nnx.train.typed_dict.DataSetDict`: the `image` entry
is always required, while `label` is required only for a conditional
:class:`.VAE`, for which it supplies the conditioning property. A plain
:class:`.AutoEncoder`, whose forward pass is deterministic, is fit with
the generic :class:`.BasicFlaxNNXTrainer`; a :class:`.VAE`, whose forward
pass needs a random key for sampling, is fit with
:class:`.FlaxNNXVAETrainer`.
"""
