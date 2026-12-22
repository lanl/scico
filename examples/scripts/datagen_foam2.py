#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

"""
Foam Data Generation for NN Training
====================================

This example demonstrates how to generate synthetic foam data
for training neural network models.
"""

# isort: off
import os
import numpy as np

import logging
import ray

ray.init(logging_level=logging.ERROR)  # need to call init before jax import: ray-project/ray#44087

# Set an arbitrary processor count (only applies if GPU is not available).
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

import komplot as kplt
from scico.flax.examples import load_foam_data
from scico.flax.examples.data_generation import generate_foam2_images

"""
Read data from cache or generate if not available.
"""
N = 64  # phantom size
train_nimg = 536  # number of training images
test_nimg = 64  # number of testing images
nimg = train_nimg + test_nimg

train_ds, test_ds = load_foam_data(
    train_nimg,
    test_nimg,
    N,
    generate_foam2_images,
    verbose=True,
)


"""
Plot randomly selected sample.
"""
indx_tr = np.random.randint(0, train_nimg)
indx_te = np.random.randint(0, test_nimg)
fig, axes = kplt.subplots(nrows=1, ncols=2, figsize=(9, 9))
kplt.imview(train_ds["image"][indx_tr, ..., 0], title="Ground truth - Training Sample", ax=axes[0])
kplt.imview(
    test_ds["image"][indx_te, ..., 0],
    title="Ground truth - Testing Sample",
    ax=axes[1],
)
fig.suptitle(r"Training and Testing samples")
fig.tight_layout()
fig.colorbar(
    axes[1].get_images()[0],
    ax=axes,
    shrink=0.5,
    pad=0.05,
    label="Arbitrary Units",
)
fig.show()


input("\nWaiting for input to close figures and exit")
