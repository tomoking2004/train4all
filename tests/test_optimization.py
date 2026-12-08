"""The scheduler's interval, ``total_steps``, and ``Optimization`` on its own."""

import warnings
from collections.abc import Iterator
from typing import Literal

import pytest
import torch
import torch.nn as nn
from conftest import TinyTrainer, make_loader
from torch.optim.lr_scheduler import LRScheduler, OneCycleLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader, IterableDataset

from train4all import Phase
from train4all._trainer.optimization import (
    Optimization,
    validate_accumulation_steps,
    validate_amp,
)

# ── Optimization on its own ───────────────────────────────────────────────────


def _optimization(*, accumulation_steps: int = 1) -> Optimization:
    opt = Optimization(torch.device("cpu"), amp=None, accumulation_steps=accumulation_steps)
    net = nn.Linear(2, 1)
    opt.optimizer = torch.optim.SGD(net.parameters(), lr=1.0)
    return opt


def _update(opt: Optimization) -> None:
    opt.update(max_grad_norm=None, before_step=lambda: None)


def _calls(opt: Optimization, record: list[str]) -> None:
    assert isinstance(opt.scheduler, LRScheduler)
    original = opt.scheduler.step

    def step(*args, **kwargs):
        record.append("step")
        return original(*args, **kwargs)

    opt.scheduler.step = step  # type: ignore[method-assign]


def test_a_per_step_scheduler_advances_on_each_update_not_at_the_epoch_end():
    opt = _optimization()
    opt.set_scheduler(StepLR, interval="step", step_size=1, gamma=0.5)
    record: list[str] = []
    _calls(opt, record)

    for _ in range(3):
        assert opt.optimizer is not None
        opt.backward(opt.optimizer.param_groups[0]["params"][0].sum(), 1.0)
        _update(opt)
    assert record == ["step"] * 3

    opt.end_epoch()
    assert record == ["step"] * 3


def test_a_per_epoch_scheduler_advances_only_at_the_epoch_end():
    opt = _optimization()
    opt.set_scheduler(StepLR, step_size=1, gamma=0.5)
    record: list[str] = []
    _calls(opt, record)

    _update(opt)
    assert record == []
    opt.end_epoch()
    assert record == ["step"]


def test_a_refused_interval_leaves_the_registered_scheduler():
    opt = _optimization()
    opt.set_scheduler(StepLR, step_size=1)
    before = opt.scheduler

    with pytest.raises(ValueError, match="interval"):
        opt.set_scheduler(StepLR, interval="batch", step_size=1)  # type: ignore[arg-type]

    assert opt.scheduler is before
    assert opt.scheduler_interval == "epoch"


@pytest.mark.parametrize("as_instance", [False, True])
def test_a_plateau_scheduler_refuses_the_step_interval_and_keeps_the_old_one(as_instance):
    opt = _optimization()
    opt.set_scheduler(StepLR, interval="step", step_size=1)
    before = opt.scheduler
    assert opt.optimizer is not None
    plateau = ReduceLROnPlateau(opt.optimizer) if as_instance else ReduceLROnPlateau

    with pytest.raises(ValueError, match="ReduceLROnPlateau"):
        opt.set_scheduler(plateau, interval="step")

    assert opt.scheduler is before
    assert opt.scheduler_interval == "step"


def test_a_plateau_scheduler_still_works_per_epoch():
    opt = _optimization()
    opt.set_scheduler(ReduceLROnPlateau)
    opt.end_epoch(1.0)
    with pytest.raises(ValueError, match="needs the value"):
        opt.end_epoch()


def test_clear_forgets_the_scheduler_and_its_interval():
    opt = _optimization()
    opt.set_scheduler(StepLR, interval="step", step_size=1)
    opt.clear()

    assert opt.optimizer is None
    assert opt.scheduler is None
    assert opt.scheduler_interval == "epoch"


def test_the_accumulation_cycle_closes_on_the_nth_step_and_on_a_known_tail():
    opt = _optimization(accumulation_steps=3)

    assert [opt.closes_cycle(s, 7) for s in range(1, 8)] == [
        False, False, True, False, False, True, True,
    ]
    # Unknown length: the tail cannot be told, so only the multiples close.
    assert [opt.closes_cycle(s, 0) for s in range(1, 8)] == [
        False, False, True, False, False, True, False,
    ]


def test_validators():
    assert validate_amp("BF16") == "bf16"
    assert validate_amp(True) is True
    assert validate_amp(None) is None
    with pytest.raises(ValueError, match="amp"):
        validate_amp("fp8")
    assert validate_accumulation_steps(2) == 2
    with pytest.raises(ValueError, match="accumulation_steps"):
        validate_accumulation_steps(0)


# ── The step interval in a run ────────────────────────────────────────────────


class PerStep(TinyTrainer):
    interval: Literal["epoch", "step"] = "step"

    def setup(self) -> None:
        super().setup()
        self.set_scheduler(StepLR, interval=self.interval, step_size=1000)
        assert self.scheduler is not None
        self.stepped = 0
        original = self.scheduler.step

        def step(*args, **kwargs):
            self.stepped += 1
            return original(*args, **kwargs)

        self.scheduler.step = step  # type: ignore[method-assign]


def _train(run_dir, *, interval: Literal["epoch", "step"] = "step", accumulation_steps=1, n=20, epochs=2):
    class T(PerStep):
        pass

    T.interval = interval
    trainer = T(
        num_epochs=epochs, learning_rate=0.1, run_dir=run_dir, seed=0,
        progress_bar=False, accumulation_steps=accumulation_steps,
    )
    trainer.train(Phase("train", make_loader(n), training=True))
    return trainer


def test_a_per_step_scheduler_in_a_run_steps_per_update_not_per_epoch(tmp_path):
    trainer = _train(tmp_path / "a", n=20, epochs=2)  # 5 batches x 2 epochs

    assert trainer.stepped == 10


def test_a_per_epoch_scheduler_in_a_run_steps_once_per_epoch(tmp_path):
    trainer = _train(tmp_path / "a", interval="epoch", n=20, epochs=2)

    assert trainer.stepped == 2


def test_accumulation_steps_the_scheduler_once_per_cycle_tail_included(tmp_path):
    # 5 batches, cycles of 3: one full cycle and a tail of 2 -> 2 updates per epoch.
    trainer = _train(tmp_path / "a", accumulation_steps=3, n=20, epochs=2)

    assert trainer.stepped == 4


def test_a_run_ends_with_a_one_cycle_scheduler_at_its_last_step(tmp_path):
    class Cycle(TinyTrainer):
        def setup(self) -> None:
            super().setup()
            self.set_scheduler(
                OneCycleLR, interval="step", max_lr=0.1, total_steps=self.total_steps,
            )

    trainer = Cycle(
        num_epochs=2, run_dir=tmp_path / "a", seed=0, progress_bar=False,
        accumulation_steps=3,
    )
    trainer.train(Phase("train", make_loader(20), training=True))

    assert trainer.total_steps == 4
    assert trainer.scheduler is not None
    assert trainer.scheduler.last_epoch == 4


# ── total_steps ───────────────────────────────────────────────────────────────


class Stream(IterableDataset):
    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for _ in range(8):
            yield torch.randn(4), torch.tensor(0)


def _collect(messages: list[str]):
    def print_(text="", *_args, **_kwargs):
        messages.append(str(text))

    return print_


def _tiny(run_dir, **kw) -> TinyTrainer:
    return TinyTrainer(
        num_epochs=kw.pop("num_epochs", 4), learning_rate=0.1, run_dir=run_dir,
        progress_bar=False, seed=0, **kw,
    )


def _seen_by_setup(run_dir, *phases, **kw) -> list[int | None]:
    seen: list[int | None] = []

    class T(TinyTrainer):
        def setup(self) -> None:
            super().setup()
            seen.append(self.total_steps)

    T(num_epochs=4, learning_rate=0.1, run_dir=run_dir, progress_bar=False, seed=0, **kw).train(
        *phases
    )
    return seen


def test_total_steps_is_none_before_train(tmp_path):
    assert _tiny(tmp_path / "a").total_steps is None


@pytest.mark.parametrize(
    ("accumulation_steps", "n", "expected"),
    [(1, 20, 20), (3, 20, 8), (3, 12, 4)],  # 5 batches / 3 batches, over 4 epochs
)
def test_setup_sees_the_whole_runs_update_count(tmp_path, accumulation_steps, n, expected):
    seen = _seen_by_setup(
        tmp_path / "a", Phase("train", make_loader(n), training=True),
        accumulation_steps=accumulation_steps,
    )

    assert seen == [expected]


def test_total_steps_counts_only_training_phases_and_honors_every(tmp_path):
    seen = _seen_by_setup(
        tmp_path / "a",
        Phase("train", make_loader(20), training=True),            # 5 x 4 = 20
        Phase("extra", make_loader(12), training=True, every=2),   # 3 x 2 = 6
        Phase("val", make_loader(40)),                             # not training
    )

    assert seen == [26]


def test_total_steps_is_none_for_a_training_loader_without_a_length(tmp_path):
    seen = _seen_by_setup(
        tmp_path / "a", Phase("train", DataLoader(Stream(), batch_size=4), training=True),
    )

    assert seen == [None]


def test_total_steps_ignores_a_loader_without_length_in_an_eval_phase(tmp_path):
    seen = _seen_by_setup(
        tmp_path / "a",
        Phase("train", make_loader(20), training=True),
        Phase("val", DataLoader(Stream(), batch_size=4)),
    )

    assert seen == [20]


def test_total_steps_is_unchanged_by_resuming_and_by_early_stopping(tmp_path):
    run_dir = tmp_path / "a"
    train = Phase("train", make_loader(20), training=True)
    first = _tiny(run_dir, num_epochs=2)
    first.train(train)

    resumed = _tiny(run_dir, num_epochs=4)
    resumed.train(train)
    assert resumed.total_steps == 20

    stopped = _tiny(tmp_path / "b", num_epochs=4, patience=1, monitor="val loss")
    stopped.train(train, Phase("val", make_loader(8)))
    assert stopped.total_steps == 20


def test_a_setup_that_ran_before_train_leaves_a_warning_and_clear_setup_cures_it(tmp_path, monkeypatch):
    seen: list[int | None] = []

    class T(TinyTrainer):
        def setup(self) -> None:
            super().setup()
            seen.append(self.total_steps)

    def make(run_dir):
        return T(
            num_epochs=1, learning_rate=0.1, run_dir=run_dir, progress_bar=False, seed=0,
        )

    train = Phase("train", make_loader(8), training=True)
    messages: list[str] = []

    trainer = make(tmp_path / "a")
    trainer.ensure_setup()  # what test() and load_weights() do first
    monkeypatch.setattr(trainer, "print", _collect(messages))
    trainer.train(train)
    assert seen == [None]
    assert any("setup() ran before train() was called" in m for m in messages)

    seen.clear()
    messages.clear()
    again = make(tmp_path / "b")
    again.ensure_setup()
    again.clear_setup()
    monkeypatch.setattr(again, "print", _collect(messages))
    again.train(train)
    assert seen == [None, 2]
    assert not any("setup() ran before" in m for m in messages)


def test_reading_total_steps_after_setup_does_not_withdraw_the_warning(tmp_path, monkeypatch):
    class T(TinyTrainer):
        def setup(self) -> None:
            super().setup()
            self.seen = self.total_steps

    messages: list[str] = []
    trainer = T(num_epochs=1, learning_rate=0.1, run_dir=tmp_path / "a", progress_bar=False, seed=0)
    trainer.ensure_setup()
    assert trainer.total_steps is None  # a look from outside, once setup() is over
    monkeypatch.setattr(trainer, "print", _collect(messages))
    trainer.train(Phase("train", make_loader(8), training=True))

    assert any("setup() ran before train() was called" in m for m in messages)


def test_reading_total_steps_before_setup_draws_no_warning(tmp_path, monkeypatch):
    class T(TinyTrainer):
        def setup(self) -> None:
            super().setup()
            self.seen = self.total_steps

    messages: list[str] = []
    trainer = T(num_epochs=1, learning_rate=0.1, run_dir=tmp_path / "a", progress_bar=False, seed=0)
    assert trainer.total_steps is None  # before setup() has run at all
    monkeypatch.setattr(trainer, "print", _collect(messages))
    trainer.train(Phase("train", make_loader(8), training=True))

    assert trainer.seen == 2
    assert not any("setup() ran before" in m for m in messages)


def test_a_setup_that_never_read_total_steps_draws_no_warning(tmp_path, monkeypatch):
    messages: list[str] = []
    trainer = _tiny(tmp_path / "a", num_epochs=1)
    trainer.ensure_setup()
    monkeypatch.setattr(trainer, "print", _collect(messages))
    trainer.train(Phase("train", make_loader(8), training=True))

    assert not any("setup() ran before" in m for m in messages)


def test_nothing_warns_in_python_either(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _tiny(tmp_path / "a", num_epochs=1).train(Phase("train", make_loader(8), training=True))
