import hashlib
import json
import os
import tempfile
from typing import Any

import numpy as np

import jax

import pytest
from test_nnx_trainer import SetupTest

from flax import nnx
from scico.flax_nnx._models import DnCNNNet, ResNet
from scico.flax_nnx.train.checkpoints import (
    checkpoint_restore,
    checkpoint_restore_with_config,
    checkpoint_save,
    have_orbax,
)
from scico.flax_nnx.train.optax_utils import (
    build_optax_optimizer,
    create_exp_lr_schedule,
)
from scico.flax_nnx.train.trainer import BasicFlaxNNXTrainer


@pytest.fixture(scope="module")
def testobj():
    yield SetupTest()


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
def test_checkpoint(testobj):
    depth = 3
    model = DnCNNNet(
        depth,
        testobj.chn,
        testobj.model_conf["num_filters"],
        rngs=nnx.Rngs(np.random.randint(10)),
    )
    model2 = DnCNNNet(
        depth,
        testobj.chn,
        testobj.model_conf["num_filters"],
        rngs=nnx.Rngs(4444),
    )

    temp_dir = tempfile.TemporaryDirectory()
    workdir = os.path.join(temp_dir.name, "temp_ckp")

    train_conf = dict(testobj.train_conf)

    # Optimizer creation
    train_conf["lr_schedule"] = create_exp_lr_schedule
    train_conf["lr_decay_rate"] = 0.95
    tx = build_optax_optimizer(train_conf)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    # State initialization
    state = nnx.state((model, optimizer))
    epoch = 0

    try:
        checkpoint_save(state, epoch, testobj.train_conf, workdir)
        state_in, step = checkpoint_restore(state, workdir)

    except Exception as e:
        print(e)
        assert 0
    else:
        assert step == epoch

        # Restore model2 from checkpoint
        nnx.update((model2, optimizer), state_in)

        # Verify forward pass and optimizer step count match
        test_input = jax.random.normal(jax.random.key(42), testobj.train_ds["image"][:4].shape)
        np.testing.assert_allclose(model(test_input), model2(test_input))
        assert optimizer.step.get_value() == step


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
@pytest.mark.parametrize("model_cls", [DnCNNNet, ResNet])
def test_checkpointing_from_trainer(testobj, model_cls):
    depth = 3
    model = model_cls(
        depth, testobj.chn, testobj.model_conf["num_filters"], rngs=nnx.Rngs(np.random.randint(10))
    )
    model2 = model_cls(depth, testobj.chn, testobj.model_conf["num_filters"], rngs=nnx.Rngs(4444))

    temp_dir = tempfile.TemporaryDirectory()
    workdir = os.path.join(temp_dir.name, "temp_ckp")

    train_conf = dict(testobj.train_conf)
    train_conf["checkpointing"] = True
    train_conf["workdir"] = workdir

    try:
        trainer = BasicFlaxNNXTrainer(
            train_conf,
            model,
            testobj.train_ds,
            testobj.test_ds,
        )
        trainer.train()

    except Exception as e:
        print(e)
        assert 0
    else:
        # Restore model2 from checkpoint
        # Dum optimizer creation
        tx = build_optax_optimizer(train_conf)
        optimizer2 = nnx.Optimizer(model2, tx, wrt=nnx.Param)
        # State initialization
        state2 = nnx.state((model2, optimizer2))
        state_in, step = checkpoint_restore(state2, workdir)
        nnx.update((model2, optimizer2), state_in)
        model2.eval()
        # Verify forward pass and optimizer step count match
        model.eval()
        model2.eval()
        test_input = jax.random.normal(jax.random.key(42), testobj.train_ds["image"][:4].shape)
        np.testing.assert_allclose(model(test_input), model2(test_input))
        assert train_conf["num_epochs"] == step


def _checkpoint_digest(workdir):
    """Content hash of every file under `workdir`, keyed by relative path.

    Used to confirm that a checkpoint cache is left byte-for-byte
    unchanged, which comparing directory listings alone would not catch.
    """
    digest = {}
    for root, _, files in os.walk(workdir):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as f:
                digest[os.path.relpath(path, workdir)] = hashlib.sha256(f.read()).hexdigest()
    return digest


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
def test_checkpointing_retrain(testobj, monkeypatch):
    """Regression test for the ``flax_nnx`` analogue of #707.

    A completed training run should not silently restore from an
    existing checkpoint when retraining is explicitly requested, and the
    existing checkpoint in `workdir` should not be disturbed by doing so.
    """
    import scico.flax_nnx.train.trainer as nnx_trainer_mod

    depth = 3
    model = DnCNNNet(
        depth, testobj.chn, testobj.model_conf["num_filters"], rngs=nnx.Rngs(np.random.randint(10))
    )

    temp_dir = tempfile.TemporaryDirectory()
    workdir = os.path.join(temp_dir.name, "temp_ckp")

    train_conf = dict(testobj.train_conf)
    train_conf["checkpointing"] = True
    train_conf["workdir"] = workdir

    # First run: train to completion and checkpoint.
    trainer = BasicFlaxNNXTrainer(train_conf, model, testobj.train_ds, testobj.test_ds)
    trainer.train()
    ckpt_entries = sorted(os.listdir(workdir))
    assert ckpt_entries
    ckpt_digest = _checkpoint_digest(workdir)

    calls = []
    orig_restore = checkpoint_restore

    def recording_restore(*args, **kwargs):
        calls.append(True)
        return orig_restore(*args, **kwargs)

    monkeypatch.setattr(nnx_trainer_mod, "checkpoint_restore", recording_restore)

    # Second run, same config, no retrain: the existing checkpoint is
    # restored from `workdir`.
    model2 = DnCNNNet(depth, testobj.chn, testobj.model_conf["num_filters"], rngs=nnx.Rngs(4444))
    trainer2 = BasicFlaxNNXTrainer(train_conf, model2, testobj.train_ds, testobj.test_ds)
    trainer2.train()
    assert calls == [True]
    assert trainer2.workdir == workdir

    calls.clear()

    # Third run, with retraining requested: training starts from scratch,
    # writing to a disposable directory rather than `workdir`, and does
    # not restore from the existing checkpoint.
    model3 = DnCNNNet(depth, testobj.chn, testobj.model_conf["num_filters"], rngs=nnx.Rngs(5555))
    train_conf["retrain"] = True
    trainer3 = BasicFlaxNNXTrainer(train_conf, model3, testobj.train_ds, testobj.test_ds)

    # The disposable directory is created by train rather than at
    # construction, so capture it from within the training loop.
    tmp_workdirs = []
    orig_one_train_epoch_fn = trainer3.one_train_epoch_fn

    def recording_one_train_epoch_fn(*args, **kwargs):
        tmp_workdirs.append(trainer3.ckpt_workdir)
        return orig_one_train_epoch_fn(*args, **kwargs)

    trainer3.one_train_epoch_fn = recording_one_train_epoch_fn
    trainer3.train()
    assert calls == []

    tmp_workdir = tmp_workdirs[0]
    assert tmp_workdir != workdir

    # The publicly documented workdir attribute keeps reflecting the
    # configured directory throughout; only the effective checkpoint
    # directory for this run is redirected to a disposable temporary one.
    assert trainer3.workdir == workdir
    # Disposable checkpoint directory is removed once training completes,
    # and the effective checkpoint directory again names an existing one...
    assert not os.path.exists(tmp_workdir)
    assert trainer3.ckpt_workdir == workdir
    # ...and the original cache in workdir is untouched, down to the
    # contents of every checkpoint file, not just its file names.
    assert sorted(os.listdir(workdir)) == ckpt_entries
    assert _checkpoint_digest(workdir) == ckpt_digest


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
def test_checkpointing_retrain_exception(testobj):
    """Regression test for the ``flax_nnx`` analogue of #707.

    The disposable checkpoint directory created for a forced retraining
    run must be cleaned up even when training raises partway through, and
    the existing checkpoint cache in `workdir` must remain untouched.
    """
    depth = 3
    model = DnCNNNet(
        depth, testobj.chn, testobj.model_conf["num_filters"], rngs=nnx.Rngs(np.random.randint(10))
    )

    temp_dir = tempfile.TemporaryDirectory()
    workdir = os.path.join(temp_dir.name, "temp_ckp")

    train_conf = dict(testobj.train_conf)
    train_conf["checkpointing"] = True
    train_conf["workdir"] = workdir

    # First run: train to completion and checkpoint.
    trainer = BasicFlaxNNXTrainer(train_conf, model, testobj.train_ds, testobj.test_ds)
    trainer.train()
    ckpt_entries = sorted(os.listdir(workdir))
    assert ckpt_entries
    ckpt_digest = _checkpoint_digest(workdir)

    # Second run, with retraining requested, fails partway through the
    # training loop, after its disposable checkpoint directory has already
    # been created.
    model2 = DnCNNNet(depth, testobj.chn, testobj.model_conf["num_filters"], rngs=nnx.Rngs(6666))
    train_conf["retrain"] = True
    trainer2 = BasicFlaxNNXTrainer(train_conf, model2, testobj.train_ds, testobj.test_ds)

    tmp_workdirs = []

    def _raise(*args, **kwargs):
        tmp_workdirs.append(trainer2.ckpt_workdir)
        raise RuntimeError("Injected failure for testing.")

    trainer2.one_train_epoch_fn = _raise
    with pytest.raises(RuntimeError, match="Injected failure"):
        trainer2.train()

    tmp_workdir = tmp_workdirs[0]
    assert tmp_workdir != workdir

    # Disposable checkpoint directory is removed despite the failure, and
    # both directory attributes are left naming an existing directory...
    assert not os.path.exists(tmp_workdir)
    assert trainer2.workdir == workdir
    assert trainer2.ckpt_workdir == workdir
    # ...and the original cache in workdir is untouched.
    assert sorted(os.listdir(workdir)) == ckpt_entries
    assert _checkpoint_digest(workdir) == ckpt_digest


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
def test_checkpoint_exception(testobj):
    depth = 3
    model = DnCNNNet(
        depth, testobj.chn, testobj.model_conf["num_filters"], rngs=nnx.Rngs(np.random.randint(10))
    )

    temp_dir = tempfile.TemporaryDirectory()
    workdir = os.path.join(temp_dir.name, "temp_ckp")

    train_conf = dict(testobj.train_conf)

    # Optimizer creation
    train_conf["lr_schedule"] = create_exp_lr_schedule
    train_conf["lr_decay_rate"] = 0.95
    tx = build_optax_optimizer(train_conf)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    # State initialization
    state = nnx.state((model, optimizer))

    with pytest.raises(FileNotFoundError):
        checkpoint_restore(state, workdir)


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
@pytest.mark.parametrize("restore", [checkpoint_restore, checkpoint_restore_with_config])
def test_checkpoint_restore_empty_workdir(testobj, monkeypatch, restore):
    """Restore from a directory that exists but holds no checkpoints.

    The passed-in state should be returned unchanged, with the step, and
    the configuration where applicable, as ``None``, and the checkpoint
    manager should be closed even though no checkpoint is read.
    """
    import orbax.checkpoint as ocp

    closed = []

    class RecordingCheckpointManager(ocp.CheckpointManager):
        def close(self):
            closed.append(True)
            super().close()

    monkeypatch.setattr(ocp, "CheckpointManager", RecordingCheckpointManager)

    model = DnCNNNet(
        3, testobj.chn, testobj.model_conf["num_filters"], rngs=nnx.Rngs(np.random.randint(10))
    )
    tx = build_optax_optimizer(dict(testobj.train_conf))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    state = nnx.state((model, optimizer))

    with tempfile.TemporaryDirectory() as workdir:
        returned = restore(state, workdir, ok_no_ckpt=True)

    assert returned[0] is state
    assert all(value is None for value in returned[1:])
    assert closed == [True]


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
def test_checkpoint_with_config(testobj):
    depth = 3
    model = DnCNNNet(
        depth,
        testobj.chn,
        testobj.model_conf["num_filters"],
        rngs=nnx.Rngs(np.random.randint(10)),
    )
    model2 = DnCNNNet(
        depth,
        testobj.chn,
        testobj.model_conf["num_filters"],
        rngs=nnx.Rngs(4444),
    )

    temp_dir = tempfile.TemporaryDirectory()
    workdir = os.path.join(temp_dir.name, "temp_ckp")

    train_conf = dict(testobj.train_conf)

    # Optimizer creation
    tx = build_optax_optimizer(train_conf)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    # State initialization
    state = nnx.state((model, optimizer))
    epoch = 0

    try:
        checkpoint_save(state, epoch, testobj.train_conf, workdir)
        state_in, config_in, step = checkpoint_restore_with_config(state, workdir)

    except Exception as e:
        print(e)
        assert 0
    else:
        assert step == epoch

        # Restore model2 from checkpoint
        nnx.update((model2, optimizer), state_in)

        # Verify forward pass and optimizer step count match
        test_input = jax.random.normal(jax.random.key(42), testobj.train_ds["image"][:4].shape)
        np.testing.assert_allclose(model(test_input), model2(test_input))
        assert optimizer.step.get_value() == step

        config1 = filter_unserializable_metadata(testobj.train_conf)
        config2 = filter_unserializable_metadata(config_in)

        assert config1 == config2

        # chex.assert_trees_all_close(config1, config2, rtol=1e-6, atol=1e-6)
        # chex.assert_trees_all_equal_comparator(safe_compare, safe_compare, config1, config2)

        # chex.assert_trees_all_equal_comparator(safe_compare, safe_compare, testobj.train_conf, config_in)


def safe_compare(a, b):
    if isinstance(a, str) or isinstance(b, str):
        assert a == b, f"String mismatch: {a!r} != {b!r}"
    else:
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def filter_unserializable_metadata(obj):
    """Recursively remove elements that are not JSON-serializable.

    Args:
        obj: Object to filter.

    Returns:
        A copy of the structure with non-serializable elements removed.
    """
    if isinstance(obj, dict):
        cleaned_dict: dict[str, Any] = {}
        for k, v in obj.items():
            if _is_serializable(v):
                cleaned_dict[str(k)] = filter_unserializable_metadata(v)
        return cleaned_dict

    elif isinstance(obj, (list, tuple)):
        return [filter_unserializable_metadata(v) for v in obj if _is_serializable(v)]

    return obj if _is_serializable(obj) else None


def _is_serializable(obj) -> bool:
    """Check if an object or container has serializable leaf values."""
    if isinstance(obj, dict):
        return True
    if isinstance(obj, (list, tuple)):
        return True
    try:
        json.dumps(obj)
        return True
    except (TypeError, OverflowError):
        return False
