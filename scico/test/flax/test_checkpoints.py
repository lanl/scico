import hashlib
import os
import tempfile

import numpy as np

import jax

import pytest
from test_trainer import SetupTest

from flax.traverse_util import flatten_dict
from scico import flax as sflax
from scico.flax.train.checkpoints import checkpoint_restore, checkpoint_save, have_orbax
from scico.flax.train.learning_rate import create_cnst_lr_schedule
from scico.flax.train.state import create_basic_train_state


@pytest.fixture(scope="module")
def testobj():
    yield SetupTest()


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
def test_checkpoint(testobj):
    depth = 3
    model = sflax.DnCNNNet(depth, testobj.chn, testobj.model_conf["num_filters"])

    key = jax.random.key(123)
    variables = model.init(key, testobj.train_ds["image"])

    temp_dir = tempfile.TemporaryDirectory()
    workdir = os.path.join(temp_dir.name, "temp_ckp")

    # State initialization
    learning_rate = create_cnst_lr_schedule(testobj.train_conf)
    state = create_basic_train_state(
        key, testobj.train_conf, model, (testobj.N, testobj.N), learning_rate
    )
    flat_params1 = flatten_dict(state.params)
    flat_bstats1 = flatten_dict(state.batch_stats)
    params1 = [t[1] for t in sorted(flat_params1.items())]
    bstats1 = [t[1] for t in sorted(flat_bstats1.items())]

    try:
        checkpoint_save(state, testobj.train_conf, workdir)
        state_in = checkpoint_restore(state, workdir)

    except Exception as e:
        print(e)
        assert 0
    else:

        flat_params2 = flatten_dict(state_in.params)
        flat_bstats2 = flatten_dict(state_in.batch_stats)
        params2 = [t[1] for t in sorted(flat_params2.items())]
        bstats2 = [t[1] for t in sorted(flat_bstats2.items())]

        for i in range(len(params1)):
            np.testing.assert_allclose(params1[i], params2[i], rtol=1e-5)
        for i in range(len(bstats1)):
            np.testing.assert_allclose(bstats1[i], bstats2[i], rtol=1e-5)


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
@pytest.mark.parametrize("model_cls", [sflax.DnCNNNet, sflax.ResNet])
def test_checkpointing_from_trainer(testobj, model_cls):
    depth = 3
    model = model_cls(depth, testobj.chn, testobj.model_conf["num_filters"])

    temp_dir = tempfile.TemporaryDirectory()
    workdir = os.path.join(temp_dir.name, "temp_ckp")

    train_conf = dict(testobj.train_conf)
    train_conf["checkpointing"] = True
    train_conf["workdir"] = workdir
    train_conf["return_state"] = True

    # Create training object
    trainer = sflax.BasicFlaxTrainer(
        train_conf,
        model,
        testobj.train_ds,
        testobj.test_ds,
    )
    try:
        state_out, _ = trainer.train()
    except Exception as e:
        print(e)
        assert 0
    else:
        # Model parameters from training
        flat_params1 = flatten_dict(state_out.params)
        params1 = [t[1] for t in sorted(flat_params1.items())]

        # Model parameteres from checkpoint
        state_in = checkpoint_restore(state_out, workdir)
        flat_params2 = flatten_dict(state_in.params)
        params2 = [t[1] for t in sorted(flat_params2.items())]

        for i in range(len(params1)):
            np.testing.assert_allclose(params1[i], params2[i], rtol=1e-5)

        if hasattr(state_out, "batch_stats"):
            # Batch stats from training
            flat_bstats1 = flatten_dict(state_out.batch_stats)
            bstats1 = [t[1] for t in sorted(flat_bstats1.items())]
            # Batch stats from checkpoint
            flat_bstats2 = flatten_dict(state_in.batch_stats)
            bstats2 = [t[1] for t in sorted(flat_bstats2.items())]
            for i in range(len(bstats1)):
                np.testing.assert_allclose(bstats1[i], bstats2[i], rtol=1e-5)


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
def test_checkpointing_retrain(testobj):
    """Regression test for #707.

    A completed training run should not be silently skipped when
    retraining is explicitly requested, and the existing checkpoint in
    `workdir` should not be disturbed by doing so.
    """
    depth = 3
    model = sflax.DnCNNNet(depth, testobj.chn, testobj.model_conf["num_filters"])

    with tempfile.TemporaryDirectory() as temp_dir:
        workdir = os.path.join(temp_dir, "temp_ckp")

        train_conf = dict(testobj.train_conf)
        train_conf["checkpointing"] = True
        train_conf["workdir"] = workdir

        # First run: train to completion and checkpoint.
        trainer = sflax.BasicFlaxTrainer(train_conf, model, testobj.train_ds, testobj.test_ds)
        trainer.train()
        ckpt_entries = sorted(os.listdir(workdir))
        assert ckpt_entries
        ckpt_digest = _checkpoint_digest(workdir)

        # Second run, same config: the completed checkpoint is restored,
        # so no further training steps would be performed.
        trainer2 = sflax.BasicFlaxTrainer(train_conf, model, testobj.train_ds, testobj.test_ds)
        assert int(trainer2.state.step) == trainer2.num_steps

        # Third run, with retraining requested: training starts from
        # scratch, writing to a disposable directory rather than workdir.
        train_conf["retrain"] = True
        trainer3 = sflax.BasicFlaxTrainer(train_conf, model, testobj.train_ds, testobj.test_ds)
        assert int(trainer3.state.step) == 0
        # The publicly documented workdir attribute keeps reflecting the
        # configured directory; only the internal checkpoint directory for
        # this run is redirected to a disposable temporary one.
        assert trainer3.workdir == workdir
        tmp_workdir = trainer3.ckpt_workdir
        assert tmp_workdir != workdir
        assert os.path.isdir(tmp_workdir)

        trainer3.train()

        # Disposable checkpoint directory is removed once training completes...
        assert not os.path.exists(tmp_workdir)
        # ...and the original cache in workdir is untouched, down to the
        # contents of every checkpoint file, not just its file names.
        assert sorted(os.listdir(workdir)) == ckpt_entries
        assert _checkpoint_digest(workdir) == ckpt_digest


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
def test_checkpointing_retrain_exception(testobj):
    """Regression test for #707.

    The disposable checkpoint directory created for a forced retraining
    run must be cleaned up even when training raises partway through, and
    the existing checkpoint cache in `workdir` must remain untouched.
    """
    depth = 3
    model = sflax.DnCNNNet(depth, testobj.chn, testobj.model_conf["num_filters"])

    with tempfile.TemporaryDirectory() as temp_dir:
        workdir = os.path.join(temp_dir, "temp_ckp")

        train_conf = dict(testobj.train_conf)
        train_conf["checkpointing"] = True
        train_conf["workdir"] = workdir

        # First run: train to completion and checkpoint.
        trainer = sflax.BasicFlaxTrainer(train_conf, model, testobj.train_ds, testobj.test_ds)
        trainer.train()
        ckpt_entries = sorted(os.listdir(workdir))
        ckpt_digest = _checkpoint_digest(workdir)

        # Second run, with retraining requested, fails partway through the
        # training loop, after its disposable checkpoint directory has
        # already been created.
        train_conf["retrain"] = True
        trainer2 = sflax.BasicFlaxTrainer(train_conf, model, testobj.train_ds, testobj.test_ds)
        tmp_workdir = trainer2.ckpt_workdir
        assert os.path.isdir(tmp_workdir)

        def _raise(*args, **kwargs):
            raise RuntimeError("Injected failure for testing.")

        trainer2.p_train_step = _raise
        with pytest.raises(RuntimeError, match="Injected failure"):
            trainer2.train()

        # Disposable checkpoint directory is removed despite the failure...
        assert not os.path.exists(tmp_workdir)
        # ...and the original cache in workdir is untouched.
        assert sorted(os.listdir(workdir)) == ckpt_entries
        assert _checkpoint_digest(workdir) == ckpt_digest


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
def test_checkpoint_exception(testobj):
    depth = 3
    model = sflax.DnCNNNet(depth, testobj.chn, testobj.model_conf["num_filters"])

    key = jax.random.key(123)
    variables = model.init(key, testobj.train_ds["image"])

    temp_dir = tempfile.TemporaryDirectory()
    workdir = os.path.join(temp_dir.name, "temp_ckp")

    # State initialization
    learning_rate = create_cnst_lr_schedule(testobj.train_conf)
    state = create_basic_train_state(
        key, testobj.train_conf, model, (testobj.N, testobj.N), learning_rate
    )

    with pytest.raises(FileNotFoundError):
        state_in = checkpoint_restore(state, workdir)


@pytest.mark.skipif(not have_orbax, reason="orbax.checkpoint package not installed")
def test_checkpoint_restore_empty_workdir(testobj, monkeypatch):
    """Restore from a directory that exists but holds no checkpoints.

    The passed-in state should be returned unchanged, and the checkpoint
    manager should be closed even though no checkpoint is read.
    """
    import orbax.checkpoint as ocp

    closed = []

    class RecordingCheckpointManager(ocp.CheckpointManager):
        def close(self):
            closed.append(True)
            super().close()

    monkeypatch.setattr(ocp, "CheckpointManager", RecordingCheckpointManager)

    depth = 3
    model = sflax.DnCNNNet(depth, testobj.chn, testobj.model_conf["num_filters"])

    key = jax.random.key(123)

    # State initialization
    learning_rate = create_cnst_lr_schedule(testobj.train_conf)
    state = create_basic_train_state(
        key, testobj.train_conf, model, (testobj.N, testobj.N), learning_rate
    )

    with tempfile.TemporaryDirectory() as workdir:
        state_in = checkpoint_restore(state, workdir, ok_no_ckpt=True)

    assert state_in is state
    assert closed == [True]
