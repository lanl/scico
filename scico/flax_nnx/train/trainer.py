# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Integrated access to functionality for training Flax NNX models.

Assumes sharded batched data and uses data parallel training.
"""

from __future__ import annotations  # for typing support for python 3.9 or earlier

import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)


import tempfile
import time
from collections.abc import Callable
from functools import partial

import jax
from jax.experimental import mesh_utils

from flax import nnx
from scico.diagnostics import IterationStats
from scico.numpy import Array

from .checkpoints import checkpoint_restore, checkpoint_save
from .diagnostics import ArgumentStruct, stats_obj
from .input_pipeline import iterate_xy_dataset
from .losses import mse_loss
from .optax_utils import build_optax_optimizer
from .steps import eval_step, jax_train_step  # , train_step_post
from .typed_dict import ConfigDict, DataSetDict


def _epoch_loss(loss: Array | None, which: str) -> Array:
    """Return the loss of the final batch of an epoch.

    Args:
        loss: Loss of the final batch, or ``None`` if the data iterator
            yielded no batches at all.
        which: Name of the data set, used in the error message.

    Returns:
        The loss of the final batch.

    Raises:
        ValueError: If the data iterator yielded no batches, in which
            case `loss` was never assigned.
    """
    if loss is None:
        raise ValueError(
            f"The {which} data set yielded no batches, so no loss was computed; it may"
            " hold fewer samples than one batch, in which case a batch is only produced"
            " if drop_last is False."
        )
    return loss


class BasicFlaxNNXTrainer:
    """Class encapsulating Flax NNX training configuration and execution.

    Attributes:
        model: Model being trained. Updated in place by :meth:`train`.
        config: Configuration dictionary the trainer was constructed
            with.
        criterion: Loss function used for training and evaluation.
        optimizer: NNX optimizer wrapping the optax transformation built
            from `config`.
        metrics: Multi-metric object in which training and evaluation
            metrics are accumulated.
        train_ds: Training data set.
        test_ds: Evaluation data set, or ``None`` if none was given.
        batch_size: Batch size used by the data iterators.
        train_epochs: Total number of epochs to train for.
        logflag: Flag indicating whether metrics are logged.
        log_every_epochs: Interval, in epochs, at which metrics are
            computed and logged.
        itstat_object: Iteration statistics object holding the logged
            history, or ``None`` until logging is configured.
        train_time: Wall-clock duration of the last call to
            :meth:`train`, in seconds.
        checkpointing: Flag indicating whether checkpoints are written.
        retrain: Flag indicating whether training is forced to start from
            scratch, ignoring any existing checkpoint in `workdir`.
        checkpoint_every_epochs: Interval, in epochs, at which
            checkpoints are written.
        workdir: Directory in which checkpoints are stored, as
            configured.
        ckpt_workdir: Directory actually used for this run's checkpoint
            reads and writes. The same as `workdir` except during a
            forced retraining run, when it is a disposable temporary
            directory.
        model_sharding: Sharding applied to the model state.
        data_sharding: Sharding applied to each batch.
        dt_iterator_fn: Data iterator used to produce batches.
        train_step_fn: Function implementing a single training step.
        eval_step_fn: Function implementing a single evaluation step.
        one_train_epoch_fn: Function implementing one training epoch.
        one_eval_epoch_fn: Function implementing one evaluation epoch.
    """

    def __init__(
        self,
        config: ConfigDict,
        model: nnx.Module,
        train_ds: DataSetDict,
        test_ds: DataSetDict | None = None,
    ):
        """Initializer for :class:`BasicFlaxNNXTrainer`.

        Initializer for :class:`BasicFlaxNNXTrainer` to configure model
        training and evaluation loop. An Optax optimizer is used for
        parameter tuning. A data parallelism strategy is used for training.
        Data is sharded according the number of devices available.

        Args:
            config: Hyperparameter configuration.
            model: Flax nnx model to train.
            train_ds: Dictionary of training data (includes images and
                labels).
            test_ds: Dictionary of testing data (includes images and
                labels). No eval function is run if no test data
                is provided.
        """
        # Store model
        self.model = model

        # Object for storing iteration stats
        self.itstat_object: IterationStats | None = None
        self.configure_reporting(config)

        # Store datasets
        self.train_ds = train_ds
        self.test_ds = test_ds
        self.configure_data_iterators(config)

        # Configure training loop
        self.set_training_parameters(config)
        self.construct_optimizer(config)

        # Create nnx metrics object for registering training stats
        self.metrics = nnx.MultiMetric(
            loss=nnx.metrics.Average("loss"),
            snr=nnx.metrics.Average("snr"),
        )

        # Create mesh + shardings
        num_devices = jax.local_device_count()
        mesh = jax.sharding.Mesh(mesh_utils.create_device_mesh((num_devices,)), ("data",))
        self.model_sharding = jax.NamedSharding(mesh, jax.sharding.PartitionSpec())
        self.data_sharding = jax.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))

        # Store configuration
        self.config = config

    def set_training_parameters(
        self,
        config: ConfigDict,
    ) -> None:
        """Extract configuration parameters and construct training functions.

        Parameters and functions are passed in the configuration
        dictionary. Default values are used when parameters are not
        included in configuration.

        Args:
            config: Hyperparameter configuration.
        """
        self.configure_steps(config)
        self.configure_training_functions(config)

    def configure_steps(
        self,
        config: ConfigDict,
    ) -> None:
        """Configure training epochs and frequency for monitoring and checkpointing.

        Args:
            config: Hyperparameter configuration.
        """
        # Set required defaults if not present
        if "batch_size" not in config:
            self.batch_size: int = 2 * jax.device_count()
        else:
            self.batch_size = config["batch_size"]

        if "num_epochs" not in config:
            self.train_epochs: int = 10
        else:
            self.train_epochs = config["num_epochs"]

        # Set monitoring frequency or use defaults
        if "checkpoint_every_epochs" not in config:
            self.checkpoint_every_epochs: int = 10
        else:
            self.checkpoint_every_epochs = config["checkpoint_every_epochs"]

        if "log_every_epochs" not in config:
            self.log_every_epochs: int = 5
        else:
            self.log_every_epochs = config["log_every_epochs"]

    def configure_reporting(self, config: ConfigDict) -> None:
        """Configure logging and checkpointing.

        The parameters configured correspond to

        - **logflag**: A flag for logging to the output terminal the
              evolution of results. Default: ``False``.
        - **workdir**: Directory to write checkpoints. Default: execution
              directory.
        - **checkpointing**: A flag for checkpointing model state.
              Default: ``False``.
        - **retrain**: A flag to force training from scratch, ignoring
              any existing checkpoint in `workdir`. If `checkpointing`
              is also ``True``, checkpoints are written to a temporary
              directory instead of `workdir`, which is left untouched,
              and the temporary directory is removed once training
              completes. Default: ``False``.

        Args:
            config: Hyperparameter configuration.
        """

        # Determine logging configuration
        if "log" in config:
            self.logflag: bool = config["log"]
            if self.logflag:
                if "stats_obj" in config:
                    self.itstat_object, self.itstat_insert_func = config["stats_obj"]
                else:
                    self.itstat_object, self.itstat_insert_func = stats_obj()
        else:
            self.logflag = False

        # Determine checkpointing configuration
        if "workdir" in config:
            self.workdir: str = config["workdir"]
        else:
            self.workdir = "./"

        if "checkpointing" in config:
            self.checkpointing: bool = config["checkpointing"]
        else:
            self.checkpointing = False

        if "retrain" in config:
            self.retrain: bool = config["retrain"]
        else:
            self.retrain = False

        # Directory actually used for this run's checkpoint reads/writes.
        # Distinct from self.workdir only during a forced retraining run
        # (see train), so that self.workdir keeps reflecting the configured
        # directory rather than being silently redirected to a disposable
        # temporary one.
        self.ckpt_workdir: str = self.workdir
        self._retrain_tmpdir: tempfile.TemporaryDirectory | None = None

    def configure_training_functions(self, config: ConfigDict) -> None:
        """Construct training functions.

        Default functions are used if not specified in configuration.

        The parameters configured correspond to

        - **criterion**: A function that specifies the loss being minimized
              in training. Default: :func:`~scico.flax_nnx.train.losses.mse_loss`.
        - **train_step_fn**: A function that executes a training step.
              Default: :func:`~scico.flax_nnx.train.steps.jax_train_step`,
              i.e. use the standard train step.
        - **eval_step_fn**: A function that executes an eval step. Default:
              :func:`~scico.flax_nnx.train.steps.eval_step`, i.e. use the
              standard eval step.

        Args:
            config: Hyperparameter configuration.
        """

        if "criterion" in config:
            self.criterion: Callable = config["criterion"]
        else:
            if "label" in self.train_ds.keys():
                self.criterion = partial(
                    mse_loss, reduce_dims=range(1, self.train_ds["label"].ndim)
                )
            else:
                self.criterion = partial(
                    mse_loss, reduce_dims=range(1, self.train_ds["image"].ndim)
                )

        if "train_step_fn" in config:
            self.train_step_fn: Callable = config["train_step_fn"]
        else:
            self.train_step_fn = jax_train_step

        if "eval_step_fn" in config:
            self.eval_step_fn: Callable = config["eval_step_fn"]
        else:
            self.eval_step_fn = eval_step

        # self.post_lst: Optional[List[Callable]] = None
        # if "post_lst" in config:
        #    self.post_lst = config["post_lst"]

    def configure_data_iterators(
        self,
        config: ConfigDict,
    ) -> None:
        """Configure data iterators.

        Generate training data set from (input, label) pairs.

        Args:
            config: Hyperparameter configuration.
        """
        # Define buffer size for shuffling
        if "shuffle_buffer_size" in config:
            shuffle_buffer_size: int = config["shuffle_buffer_size"]
        else:
            shuffle_buffer_size = 20000
        self.dt_iterator_fn: Callable = partial(
            iterate_xy_dataset, shuffle_buffer_size=shuffle_buffer_size
        )
        # Connect data iterators with train/eval steps (for data sharding)
        self.one_train_epoch_fn = self.one_train_epoch_xy
        self.one_eval_epoch_fn = self.one_eval_epoch_xy

        self.log_data_snapshot()

    def log_data_snapshot(
        self,
    ) -> None:
        """Log datasets information.

        Log information about the loaded training and testing datasets.
        """
        if self.test_ds is not None:
            len_test = self.test_ds["image"].shape[0]
        else:
            len_test = 0

        key = "label"
        # Autoencoder data may only include input (a.k.a. image)
        if key not in self.train_ds.keys():
            key = "image"
        elif self.train_ds["label"].ndim < 3:  # label is class index (not an image)
            key = "image"

        self.log(
            "channels: %d   training signals: %d   testing"
            " signals: %d   signal size: %d\n"
            % (
                self.train_ds[key].shape[-1],  # type: ignore
                self.train_ds[key].shape[0],  # type: ignore
                len_test,
                self.train_ds[key].shape[1],  # type: ignore
            )
        )

    def construct_optimizer(self, config: ConfigDict) -> None:
        """Construct Optax optimizer for model training.

        Args:
            config: Hyperparameter configuration.
        """
        tx = build_optax_optimizer(config)
        self.optimizer = nnx.Optimizer(self.model, tx, wrt=nnx.Param)

    def one_train_epoch_xy(
        self, graphdef: nnx.GraphDef, state: nnx.State, key: jax.Array
    ) -> tuple[Array, nnx.State, jax.Array]:
        """Function that defines one epoch of training using input and output data.

        This function iterates over the whole training set using randomly shuffled batches.

        Args:
            graphdef: Graph representation of model.
            state: NNX state object including pytrees for all the
                model and optimizer graph nodes.
            key: Key for random generation of the data shuffling seed.

        Returns:
            Training loss and updated state and key.
        """
        shuffle = True
        key, step_key = jax.random.split(key)
        # Convert JAX key to NumPy seed: safer conversion: extract raw key data
        # JAX keys are typically uint32[2] arrays
        key_data = jax.random.key_data(step_key)
        seed = int(key_data[0]) & 0x7FFFFFFF  # Ensure positive int32
        loss: Array | None = None
        for batch in self.dt_iterator_fn(self.train_ds, self.batch_size, shuffle, seed):
            # Shard data
            x, y = jax.device_put(batch, self.data_sharding)
            # Train
            # self.model.train() # Switch to train mode
            loss, state = self.train_step_fn(graphdef, state, self.criterion, x, y)

        return _epoch_loss(loss, "training"), state, key

    def one_eval_epoch_xy(
        self, metrics: nnx.MultiMetric, key: jax.Array
    ) -> tuple[Array, nnx.MultiMetric, jax.Array]:
        """Function that defines one epoch of evaluation using input and output data.

        This function iterates over the whole testing set using sequential batches.

        Args:
            metrics: Multi-metric object in which to accumulate metrics.
            key: Key for random generation. Not used by this method, which
                evaluates in a fixed order; accepted and returned unchanged
                so that all the epoch functions share a signature.

        Returns:
            Testing loss and updated metrics and key.
        """
        self.model.eval()  # Switch to eval mode
        shuffle = False
        loss: Array | None = None
        for batch in self.dt_iterator_fn(self.test_ds, self.batch_size, shuffle):
            # Shard data
            x, y = jax.device_put(batch, self.data_sharding)
            # Eval step
            loss = self.eval_step_fn(self.model, self.criterion, metrics, x, y)
        return _epoch_loss(loss, "evaluation"), metrics, key

    def train(self, key: jax.Array | None = None) -> IterationStats | None:
        """Execute training loop.

        Args:
            key: Key for random generation for models that require
                randomness for training/evaluation (e.g. score).

        Returns:
            Iteration stats object obtained after executing the training
            loop. Note that the iteration stats object is not ``None`` only
            if log is enabled when configuring the training loop. The
            trained model is not returned: it is updated in place, and is
            available as the `model` attribute of this object.
        """
        epochs_offset = 0
        # Handle distributed training using nnx state
        state = nnx.state((self.model, self.optimizer))
        if self.checkpointing and self.retrain:
            # Train from scratch without disturbing any existing checkpoint
            # in self.workdir: write this run's checkpoints to a temporary
            # directory instead, removed once training completes (see
            # finally clause below). This also avoids conflicting with the
            # step numbering of any checkpoint already in self.workdir.
            # tempfile.TemporaryDirectory is used, rather than
            # tempfile.mkdtemp plus a manual shutil.rmtree, so that cleanup
            # removes the directory created here rather than whatever
            # self.ckpt_workdir happens to refer to at the end of the run,
            # and so that a failure to do so is not silently ignored.
            self._retrain_tmpdir = tempfile.TemporaryDirectory(prefix="scico_flax_nnx_retrain_")
            self.ckpt_workdir = self._retrain_tmpdir.name
        elif self.checkpointing:
            # Before distributing, try to restore if checkpointing is enabled
            ok_no_ckpt = True  # It is ok if no checkpoint is found
            state, step = checkpoint_restore(state, self.ckpt_workdir, ok_no_ckpt)
            if step is not None:
                epochs_offset = step - 1  # > 0 if restarting from checkpoint
        epoch = epochs_offset
        try:
            # Distribute state according to model sharding
            state = jax.device_put(state, self.model_sharding)
            nnx.update((self.model, self.optimizer), state)

            # A functional training loop is implemented to reduce Python overhead
            # Split before training loop
            graphdef, state = nnx.split((self.model, self.optimizer, self.metrics))

            # Execute training loop and register stats
            if key is None:
                key = jax.random.key(self.config["seed"])
            t0 = time.time()
            for epoch in range(epochs_offset, self.train_epochs):
                loss, state, key = self.one_train_epoch_fn(graphdef, state, key)
                # Update objects after training step
                nnx.update((self.model, self.optimizer, self.metrics), state)
                if (epoch + 1) % self.log_every_epochs == 0:
                    key, eval_key = jax.random.split(key)
                    self.metrics = self.update_metrics(epoch + 1, self.metrics, t0, eval_key)
                if (epoch + 1) % self.checkpoint_every_epochs == 0:
                    self.checkpoint(nnx.state((self.model, self.optimizer)), epoch + 1)

            # Wait for finishing asynchronous execution --> check if this is needed
            jax.random.normal(jax.random.key(0), ()).block_until_ready()

            self.train_time = time.time() - t0

            # Close object for iteration stats if logging
            if self.logflag:
                assert self.itstat_object is not None
                self.itstat_object.end()

            # Extract state from distributed process and update model attribute
            state = nnx.state((self.model, self.optimizer))
            state = jax.device_get(state)
            nnx.update((self.model, self.optimizer), state)

            # Final checkpointing
            self.checkpoint(state, epoch + 1)

            return self.itstat_object  # type: ignore
        finally:
            if self._retrain_tmpdir is not None:
                # Remove the temporary checkpoint directory created above
                # for this forced retraining run, and restore the effective
                # checkpoint directory, so that both attributes name an
                # existing directory once train has returned and a repeated
                # call starts from a clean state.
                self._retrain_tmpdir.cleanup()
                self._retrain_tmpdir = None
                self.ckpt_workdir = self.workdir

    def update_metrics(
        self,
        epoch: int,
        metrics: nnx.MultiMetric,
        t0: float,
        key: jax.Array | None = None,
    ) -> nnx.MultiMetric:
        """Compute metrics for current model state.

        Metrics for training and testing (eval) sets are computed and
        stored in an iteration stats object. This is executed only if
        logging is enabled.

        Args:
            epoch: Current epoch in training.
            metrics:  Diagnostic statistics computed from
                training set.
            t0: Time when training loop started.
            key: Key for random generation for models that require
                randomness for training/evaluation (e.g. score).
        """
        if not self.logflag:
            return metrics

        if key is None:
            key = jax.random.key(self.config["seed"])

        summary: dict[str, int | float] = {}

        # Get current learning rate from optax optimizer (configured to store it).
        summary["train_learning_rate"] = self.optimizer.opt_state[1].hyperparams["learning_rate"]

        # Log the training metrics
        for metric, value in metrics.compute().items():  # Compute the metrics
            summary[f"train_{metric}"] = value  # Record the metrics
            summary[f"test_{metric}"] = 0.0  # placeholder
        metrics.reset()  # Reset the metrics for the test set

        # Record current epoch and execution time
        summary["epoch"] = epoch
        summary["time"] = time.time() - t0

        if self.test_ds is not None:  # Test data available
            # Eval over testing set
            loss, metrics, key = self.one_eval_epoch_fn(metrics, key)
            # Log the test metrics
            for metric, value in metrics.compute().items():
                summary[f"test_{metric}"] = value
            metrics.reset()  # Reset the metrics for the next training epoch

        # Update iteration stats object
        assert isinstance(self.itstat_object, IterationStats)  # for mypy
        self.itstat_object.insert(self.itstat_insert_func(ArgumentStruct(**summary)))

        return metrics

    def checkpoint(self, state: nnx.State, epoch: int) -> None:  # pragma: no cover
        """Checkpoint training state if enabled.

        Args:
            state: Flax train state.
            epoch: Current training epoch.
        """
        if self.checkpointing:
            checkpoint_save(state, epoch, self.config, self.ckpt_workdir)

    def log(self, logstr: str) -> None:
        """Print stats to output terminal if logging is enabled.

        Args:
            logstr: String to be logged.
        """
        if self.logflag:
            print(logstr)
