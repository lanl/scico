#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
Diffusion Generative Model
==========================

This example demonstrates the training of a diffusion generative
model using the Flax NNX interface.

The output of the final stage is the set of generated images.
"""

# isort: off
import os
from time import time

import numpy as np

import jax

import komplot as kplt

try:
    from jax.extend.backend import get_backend  # introduced in jax 0.4.33
except ImportError:
    from jax.lib.xla_bridge import get_backend

"""
Prepare parallel processing. Set an arbitrary processor count (only
applies if GPU is not available).
"""
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
platform = get_backend().platform
print("Platform: ", platform)

from flax import nnx

from scico.flax.examples.data_generation import generate_foam2_images
from scico.flax.examples import load_foam_data, retrain_requested
from scico.flax_nnx import ConfigDict
from scico.flax_nnx.diffusion.diagnostics import stats_obj
from scico.flax_nnx.diffusion.models import ConditionalUNet
from scico.flax_nnx.diffusion.trainer_score import FlaxNNXScoreTrainer
from scico.flax_nnx.diffusion.sampling import Euler_Maruyama_sampler as sampler
from scico.flax_nnx.train.losses import huber_loss


"""
Read foam data from cache or generate if not available.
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
Preprocess data by shifting range to [-1, 1]
"""
train_ds = {"image": train_ds["image"] * 2.0 - 1.0}
test_ds = {"image": test_ds["image"] * 2.0 - 1.0}


"""
Define configuration dictionary for model and training loop.

Parameters have been selected for demonstration purposes.
"""
batch_size = jax.local_device_count() * 8

# training configuration
train_conf: ConfigDict = {
    "seed": 12345,
    "opt_type": "ADAM",
    "batch_size": batch_size,
    "num_epochs": 50,
    "base_learning_rate": 1e-4,
    "warmup_epochs": 0,
    "log_every_steps": 5,
    "log": True,
    "checkpointing": True,
    "retrain": retrain_requested(),
}


"""
Print configuration of distributed run.
"""
print(f"\nJAX process: {jax.process_index()}{' / '}{jax.process_count()}")
print(f"JAX local devices: {jax.local_devices()}\n")


"""
Construct diffusion model.
"""
shape = train_ds["image"].shape[1:-1]
channels = train_ds["image"].shape[-1]

model = ConditionalUNet(
    shape=shape,
    channels=channels,
    init_channels=train_ds["image"].shape[1],
    dim_mults=(
        1.5,
        2,
        2.5,
    ),
    kernel_size=(5, 5),
    rngs=nnx.Rngs(train_conf["seed"]),
)

# print("Model defined")
# print(model)
# nnx.display(model)

stddev_prior = 6.9

workdir = os.path.join(os.path.expanduser("~"), ".cache", "scico", "examples", "diff_nnx_out")
train_conf["workdir"] = workdir
train_conf["stddev_prior"] = stddev_prior
train_conf["criterion"] = huber_loss
train_conf["stats_obj"] = stats_obj()

# Construct training object
trainer = FlaxNNXScoreTrainer(
    train_conf,
    model,
    train_ds,
    test_ds,
)

key = jax.random.key(0x1234)
start_time = time()
stats_object = trainer.train(key)
time_train = time() - start_time


"""
Generate new samples.
"""
h = 4
w = 4
num_samples = h * w
xshape = train_ds["image"].shape[1:]
num_steps = 300
sample, sample_path = sampler(key, model, stddev_prior, xshape, num_steps, num_samples)
print(f"Generated sample shape: {sample.shape}")

"""
Evaluate trained model in terms of reconstruction time
and data fidelity.
"""
total_epochs = train_conf["num_epochs"]
total_time_train = time_train
print(
    f"{'Diffusion training':20s}{'epochs:':2s}{total_epochs:>5d}{'':21s}"
    f"{'time[s]:':10s}{total_time_train:>7.2f}"
)

"""
Plot samples.
"""
from numpy import einsum
import numpy as np

sample_ = einsum("ikjl", np.asarray(sample).reshape(h, w, shape[0], shape[1])).reshape(
    shape[0] * h, shape[1] * w
)
fig, ax = kplt.subplots(nrows=1, ncols=1, figsize=(7, 7))
kplt.imview(sample_, title="Samples", show_cbar=None, ax=ax)
fig.show()

"""
Plot convergence statistics. Statistics are generated only if a training
cycle was done (i.e. if not reading final epoch results from checkpoint).
"""
if stats_object is not None and len(stats_object.iterations) > 0:
    hist = stats_object.history(transpose=True)
    fig, ax = kplt.subplots(nrows=1, ncols=1, figsize=(9, 5))
    kplt.plot(
        hist.Epoch,
        np.vstack((hist.Train_Loss, hist.Eval_Loss)).T,
        ylog=True,
        title="Loss function",
        xlabel="Epoch",
        ylabel="Loss value",
        legend=("Train", "Test"),
        ax=ax,
    )

input("\nWaiting for input to close figures and exit")
