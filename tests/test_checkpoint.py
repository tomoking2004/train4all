"""Checkpoint owns the on-disk format, so a trainer and an inspector never disagree."""

import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import TinyTrainer, make_loader

from train4all import Checkpoint, Phase


def test_a_full_checkpoint_round_trips(trainer):
    trainer.train(Phase("train", make_loader(8), training=True))
    weights = trainer.net.weight.detach().clone()
    epoch = trainer._current_epoch

    reloaded = TinyTrainer(
        num_epochs=3, learning_rate=0.1, run_dir=trainer.run_dir, progress_bar=False,
    )
    reloaded.load_latest_checkpoint()

    torch.testing.assert_close(reloaded.net.weight.detach(), weights)
    assert reloaded._current_epoch == epoch
    assert reloaded.get_epoch_metrics()["loss"]["train"]


def test_a_weights_only_checkpoint_carries_no_optimizer(trainer):
    trainer.train(Phase("train", make_loader(8), training=True))
    path = trainer.run_dir / "weights.pth"
    trainer.save_weights(path)

    ckpt = Checkpoint.load(path)
    assert ckpt.models
    assert ckpt.optimizer_state is None
    assert ckpt.scheduler_state is None
    assert ckpt.scaler_state is None


def test_a_checkpoint_opens_with_no_model_and_no_subclass(trainer):
    trainer.train(Phase("train", make_loader(8), training=True))
    ckpt = Checkpoint.load(trainer.get_latest_checkpoint_path())

    assert ckpt.version == Checkpoint.VERSION
    assert set(ckpt.models) == {"net"}
    assert ckpt.model_summary()["net"]["parameters"] == 4 * 3 + 3
    assert ckpt.metric_names() == ["accuracy", "loss"]
    assert ckpt.training_state["current_epoch"] == trainer.num_epochs
    assert isinstance(ckpt.summary(), dict)
    assert "net" in repr(ckpt)


def test_extras_ride_along_with_both_kinds_of_save(trainer):
    trainer.ensure_setup()
    trainer.update_checkpoint_extras({"class_names": ["a", "b", "c"]})

    for save, name in ((trainer.save_checkpoint, "full.pth"), (trainer.save_weights, "w.pth")):
        path = trainer.run_dir / name
        save(path)
        assert Checkpoint.load(path).extras == {"class_names": ["a", "b", "c"]}


def test_extras_are_restored_on_load(trainer):
    trainer.ensure_setup()
    trainer.update_checkpoint_extras({"note": "baseline"})
    trainer.save_checkpoint(trainer.run_dir / "c.pth")

    fresh = TinyTrainer(run_dir=trainer.run_dir, progress_bar=False)
    fresh.load_checkpoint(trainer.run_dir / "c.pth")
    assert fresh.get_checkpoint_extras() == {"note": "baseline"}


def test_excluded_models_stay_out_of_the_file(trainer):
    trainer.ensure_setup()
    trainer.exclude_from_checkpoint("net")
    trainer.save_checkpoint(trainer.run_dir / "c.pth")
    assert Checkpoint.load(trainer.run_dir / "c.pth").models == {}


def test_the_best_checkpoint_tracks_the_monitored_metric(run_dir):
    trainer = TinyTrainer(
        num_epochs=4, learning_rate=0.1, run_dir=run_dir,
        monitor="loss", monitor_mode="min", monitor_phase="val", progress_bar=False,
    )
    trainer.train(
        Phase("train", make_loader(16), training=True),
        Phase("val", make_loader(16)),
    )
    assert trainer.has_best_checkpoint()
    best = Checkpoint.load(trainer.get_best_checkpoint_path())
    val_losses = trainer.get_epoch_metrics()["loss"]["val"]
    assert best.training_state["best_epoch"] == val_losses.index(min(val_losses)) + 1


def test_save_checkpoints_serializes_once_and_copies_the_rest(run_dir, monkeypatch):
    """best.pth and the periodic file are byte copies of latest.pth, not a second torch.save."""
    trainer = TinyTrainer(
        num_epochs=1, learning_rate=0.1, run_dir=run_dir,
        monitor="loss", monitor_phase="val", save_every=1, progress_bar=False,
    )
    serialized: list[Path] = []
    real_save = Checkpoint.save

    def recording(self, path):
        serialized.append(Path(path))
        real_save(self, path)

    monkeypatch.setattr(Checkpoint, "save", recording)
    trainer.train(
        Phase("train", make_loader(8), training=True),
        Phase("val", make_loader(8)),
    )

    latest = trainer.get_latest_checkpoint_path()
    assert serialized == [latest]
    for copy in (trainer.get_best_checkpoint_path(), trainer.get_checkpoint_path("epoch_1")):
        assert copy.read_bytes() == latest.read_bytes()


def test_a_failed_latest_write_is_not_copied_over_best(run_dir, monkeypatch):
    """The atomic save leaves last epoch's latest.pth intact; copying it would stamp a stale state as best."""
    trainer = TinyTrainer(
        num_epochs=1, learning_rate=0.1, run_dir=run_dir,
        monitor="loss", monitor_phase="val", progress_bar=False,
    )
    trainer.train(
        Phase("train", make_loader(8), training=True),
        Phase("val", make_loader(8)),
    )
    latest, best = trainer.get_latest_checkpoint_path(), trainer.get_best_checkpoint_path()
    trainer.update_checkpoint_extras({"marker": "this epoch"})   # state the file on disk lacks
    real_save = Checkpoint.save

    def refuse(self, path):
        if Path(path) == latest:
            raise OSError("disk full")
        real_save(self, path)

    monkeypatch.setattr(Checkpoint, "save", refuse)
    trainer.save_checkpoints()                  # a save failure is a warning, never a raise

    assert "marker" not in Checkpoint.load(latest).extras
    assert Checkpoint.load(best).extras["marker"] == "this epoch"


def test_an_interrupted_save_leaves_the_previous_file_untouched(run_dir, monkeypatch):
    path = run_dir / "ckpt.pth"
    Checkpoint.build(models={}, extras={"marker": "old"}, full=False).save(path)
    before = path.read_bytes()

    def dies_midway(_obj, f):
        Path(f).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", dies_midway)
    with pytest.raises(OSError, match="disk full"):
        Checkpoint.build(models={}, extras={"marker": "new"}, full=False).save(path)

    assert path.read_bytes() == before
    assert list(run_dir.iterdir()) == [path]      # and no temporary left behind


def test_an_interrupted_copy_leaves_the_previous_best_untouched(run_dir, monkeypatch):
    trainer = TinyTrainer(
        num_epochs=1, learning_rate=0.1, run_dir=run_dir,
        monitor="loss", monitor_phase="val", progress_bar=False,
    )
    trainer.train(
        Phase("train", make_loader(8), training=True),
        Phase("val", make_loader(8)),
    )
    best = trainer.get_best_checkpoint_path()
    before = best.read_bytes()
    trainer.update_checkpoint_extras({"marker": "this epoch"})

    def dies_midway(_src, dst):
        Path(dst).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copy2", dies_midway)
    trainer.save_checkpoints()                  # latest is serialized; its copy to best fails

    assert best.read_bytes() == before
    assert not list(best.parent.glob(".*.partial"))


# ── The file format ───────────────────────────────────────────────────────────


class WithScheduler(TinyTrainer):
    def setup(self) -> None:
        super().setup()
        self.set_scheduler(torch.optim.lr_scheduler.StepLR, step_size=1)


def test_a_full_checkpoint_has_exactly_the_documented_keys(run_dir):
    trainer = WithScheduler(num_epochs=1, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    trainer.train(Phase("train", make_loader(8), training=True))

    ckpt = Checkpoint.load(trainer.get_latest_checkpoint_path())
    assert set(ckpt.raw) == {
        "version", "models", "extras", "optimizer_state", "scheduler_state",
        "scaler_state", "training_state", "metrics", "custom",
    }
    assert set(ckpt.raw["training_state"]) == {
        "current_epoch", "best_value", "best_epoch", "epochs_no_improve",
    }
    assert set(ckpt.raw["metrics"]) == {"epoch", "step"}
    assert ckpt.raw["custom"] == {}


def test_a_weights_only_build_has_just_models_and_extras():
    ckpt = Checkpoint.build(models={}, extras={}, full=False)
    assert set(ckpt.raw) == {"version", "models", "extras"}
    assert Checkpoint.VERSION == "1"


def test_the_checkpoint_has_no_item_access():
    ckpt = Checkpoint.build(models={}, extras={})
    with pytest.raises(TypeError):
        ckpt["models"]  # type: ignore[index]
    with pytest.raises(TypeError):
        ckpt["models"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        _ = "models" in ckpt  # type: ignore[operator]


def test_a_checkpoint_the_trainer_wrote_loads_with_the_default_safe_load(run_dir):
    trainer = WithScheduler(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    trainer.train(Phase("train", make_loader(8), training=True))

    ckpt = Checkpoint.load(trainer.get_latest_checkpoint_path())
    assert ckpt.optimizer_state is not None
    assert ckpt.scheduler_state is not None

    resumed = WithScheduler(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    resumed.load_latest_checkpoint()
    assert resumed._current_epoch == 2


# ── Safe loading ──────────────────────────────────────────────────────────────


def _file_holding_a_path(trainer) -> Path:
    """A full checkpoint whose ``custom`` holds a ``pathlib.Path`` — a type the safe loader refuses."""
    trainer.ensure_setup()
    ckpt = trainer._build_checkpoint()
    ckpt.custom["where"] = Path("somewhere")
    path = trainer.run_dir / "with_path.pth"
    ckpt.save(path)
    return path


def test_the_safe_load_refuses_other_types_and_trusted_allows_them(trainer):
    path = _file_holding_a_path(trainer)

    with pytest.raises(pickle.UnpicklingError):
        Checkpoint.load(path)
    assert Checkpoint.load(path, trusted=True).custom["where"] == Path("somewhere")


def test_a_refused_explicit_load_warns_and_leaves_the_trainer_alone(trainer, capsys):
    path = _file_holding_a_path(trainer)
    weights = trainer.net.weight.detach().clone()
    trainer._current_epoch = 5

    trainer.load_checkpoint(path)                     # must not raise

    assert "add_safe_globals" in capsys.readouterr().out
    assert trainer._current_epoch == 5
    torch.testing.assert_close(trainer.net.weight.detach(), weights)


def test_trusted_lets_the_trainer_load_what_the_safe_load_refused(trainer):
    path = _file_holding_a_path(trainer)
    trainer._current_epoch = 5

    trainer.load_checkpoint(path, trusted=True)
    assert trainer._current_epoch == 0                # the file's, not the 5 we set

    trainer._current_epoch = 5
    trainer.load_weights(path, trusted=True)
    assert trainer._current_epoch == 5, "weights alone never rewind the training state"


def test_registering_a_safe_global_lets_the_default_load_read_it(trainer):
    path = _file_holding_a_path(trainer)

    with torch.serialization.safe_globals([type(Path())]):
        assert Checkpoint.load(path).custom["where"] == Path("somewhere")
    with pytest.raises(pickle.UnpicklingError):
        Checkpoint.load(path)                         # and the permission is gone again


def test_resume_fails_loudly_on_an_unreadable_latest_checkpoint(run_dir):
    trainer = TinyTrainer(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    latest = trainer.get_latest_checkpoint_path()
    latest.parent.mkdir(parents=True)
    latest.write_bytes(b"not a checkpoint")

    with pytest.raises(RuntimeError, match="resume=True"):
        trainer.train(Phase("train", make_loader(8), training=True))


def test_resume_fails_loudly_on_a_latest_checkpoint_the_safe_load_refuses(run_dir):
    trainer = TinyTrainer(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    trainer.ensure_setup()
    ckpt = trainer._build_checkpoint()
    ckpt.custom["where"] = Path("somewhere")
    ckpt.save(trainer.get_latest_checkpoint_path())

    with pytest.raises(RuntimeError, match="add_safe_globals"):
        trainer.train(Phase("train", make_loader(8), training=True))


def test_resume_without_a_latest_checkpoint_trains_from_scratch(run_dir):
    trainer = TinyTrainer(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    trainer.train(Phase("train", make_loader(8), training=True))
    assert trainer._current_epoch == 2


# ── Plain floats ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("make", [np.float32, lambda v: np.float64(v), torch.tensor])
def test_metric_values_are_recorded_as_plain_floats(run_dir, make):
    class Odd(TinyTrainer):
        def compute_metrics(self, batch):
            return {"odd": make(0.5)}

    trainer = Odd(num_epochs=1, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    trainer.train(Phase("train", make_loader(8), training=True))

    values = trainer.get_epoch_metrics()["odd"]["train"]
    assert values and all(type(v) is float for v in values)
    Checkpoint.load(trainer.get_latest_checkpoint_path())     # the safe load reads it back


@pytest.mark.parametrize("weigh", [lambda n: np.int64(n), lambda n: torch.tensor(n)], ids=["numpy", "tensor"])
def test_a_batch_weight_of_any_number_type_still_records_plain_floats(run_dir, weigh):
    # The epoch value is a weighted mean, so the weight's type would leak into it.
    class Weighted(TinyTrainer):
        def get_batch_weight(self, batch):
            return weigh(len(batch[0]))

    trainer = Weighted(num_epochs=1, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    trainer.train(Phase("train", make_loader(8), training=True))

    values = trainer.get_epoch_metrics()["loss"]["train"]
    assert values and all(type(v) is float for v in values)
    Checkpoint.load(trainer.get_latest_checkpoint_path())     # the safe load reads it back


# ── Format version ────────────────────────────────────────────────────────────


def _rewrite_version(path: Path, version) -> None:
    """Re-save the file at *path* with its ``version`` replaced; ``...`` removes the key."""
    raw = torch.load(path, weights_only=True)
    if version is ...:
        del raw["version"]
    else:
        raw["version"] = version
    torch.save(raw, path)


def _a_trained_run(run_dir):
    trainer = TinyTrainer(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    trainer.train(Phase("train", make_loader(8), training=True), Phase("val", make_loader(8)))
    return trainer


MISMATCHED = ["1.1", "0", "2", "", 1, None, ...]
MISMATCHED_IDS = ["1.1", "0", "2", "empty", "int", "none", "absent"]


@pytest.mark.parametrize("version", MISMATCHED, ids=MISMATCHED_IDS)
def test_checkpoint_load_still_opens_any_version(run_dir, version):
    trainer = _a_trained_run(run_dir)
    path = trainer.get_latest_checkpoint_path()
    _rewrite_version(path, version)

    ckpt = Checkpoint.load(path)
    assert ckpt.version == (None if version is ... else version)
    assert set(ckpt.models) == {"net"}


@pytest.mark.parametrize("version", MISMATCHED, ids=MISMATCHED_IDS)
def test_the_trainer_refuses_a_checkpoint_of_another_version_whole(run_dir, version, capsys):
    trained = _a_trained_run(run_dir)
    path = trained.get_latest_checkpoint_path()
    _rewrite_version(path, version)

    class Spy(TinyTrainer):
        loaded = False

        def on_load_checkpoint(self, checkpoint):
            self.loaded = True

    fresh = Spy(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    fresh.ensure_setup()
    weights = fresh.net.weight.detach().clone()
    fresh._metrics.epoch["marker"] = {"train": [1.0]}

    fresh.load_checkpoint(path)                       # warns, does not raise
    out = capsys.readouterr().out
    assert f"Failed to load checkpoint '{path}'" in out
    assert "this train4all loads version '1' only" in out
    assert "Checkpoint.load() still opens it" in out
    assert ("no format version" if version is ... or version is None else "format version") in out

    torch.testing.assert_close(fresh.net.weight.detach(), weights)
    assert fresh._current_epoch == 0
    assert fresh._best_epoch is None
    assert fresh._metrics.epoch == {"marker": {"train": [1.0]}}
    assert fresh.get_checkpoint_extras() == {}
    assert not fresh.loaded


def test_the_message_names_the_version_the_file_carries(run_dir, capsys):
    trainer = _a_trained_run(run_dir)
    path = trainer.get_latest_checkpoint_path()
    _rewrite_version(path, "1.1")
    trainer.load_checkpoint(path)
    out = capsys.readouterr().out
    assert "the file carries format version '1.1', and this train4all loads version '1' only" in out

    _rewrite_version(path, ...)
    trainer.load_checkpoint(path)
    assert "the file carries no format version, and this train4all loads" in capsys.readouterr().out


@pytest.mark.parametrize("load", [
    "load_checkpoint", "load_weights", "load_latest_checkpoint", "load_best_checkpoint",
    "load_best_weights",
])
def test_every_load_the_trainer_offers_refuses_another_version(run_dir, load, capsys):
    trained = _a_trained_run(run_dir)
    for path in (trained.get_latest_checkpoint_path(), trained.get_best_checkpoint_path()):
        _rewrite_version(path, "1.1")

    fresh = TinyTrainer(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    fresh.ensure_setup()
    weights = fresh.net.weight.detach().clone()

    method = getattr(fresh, load)
    if load in ("load_checkpoint", "load_weights"):
        method(trained.get_latest_checkpoint_path())
    else:
        method()

    assert "Failed to load checkpoint" in capsys.readouterr().out
    torch.testing.assert_close(fresh.net.weight.detach(), weights)
    assert fresh._current_epoch == 0


def test_test_with_use_best_takes_no_weights_from_another_version(run_dir, capsys):
    trained = _a_trained_run(run_dir)
    _rewrite_version(trained.get_best_checkpoint_path(), "1.1")

    fresh = TinyTrainer(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    fresh.ensure_setup()
    weights = fresh.net.weight.detach().clone()
    fresh.test(make_loader(8), use_best=True)

    assert "Failed to load checkpoint" in capsys.readouterr().out
    torch.testing.assert_close(fresh.net.weight.detach(), weights)


@pytest.mark.parametrize("version", ["1.1", ...], ids=["other", "absent"])
def test_resume_fails_loudly_on_a_latest_checkpoint_of_another_version(run_dir, version):
    trained = _a_trained_run(run_dir)
    _rewrite_version(trained.get_latest_checkpoint_path(), version)

    fresh = TinyTrainer(num_epochs=4, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    with pytest.raises(RuntimeError, match="loads version '1' only"):
        fresh.train(Phase("train", make_loader(8), training=True))
    assert fresh._current_epoch == 0


def test_a_checkpoint_of_the_current_version_still_loads(run_dir):
    trained = _a_trained_run(run_dir)
    path = trained.get_latest_checkpoint_path()
    _rewrite_version(path, Checkpoint.VERSION)

    fresh = TinyTrainer(num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False)
    fresh.load_checkpoint(path)
    assert fresh._current_epoch == 2
