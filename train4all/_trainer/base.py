"""The training loop itself, and the order in which everything happens.

``BaseTrainer`` is what is left once each other concern has been handed to the
collaborator that owns it: the on-disk format to :class:`~train4all.Checkpoint`, what a
run measured to :class:`~train4all.MetricStore`, the modules to ``ModelLedger``, how a
loss becomes an update to ``Optimization``, the console to ``Report``, the shape of an
epoch to :class:`~train4all.Phase`, and the host to the probes in ``_utils``. What
remains here is the sequence — when a phase runs, when gradients are applied, when a
checkpoint is written — and the ``on_*`` hooks a subclass reaches into that sequence
through.

Handing a concern out did not widen the API. ``Checkpoint``, ``MetricStore`` and
``Phase`` are exported because each is worth holding on its own — the first two read a
finished run with no trainer in sight. ``ModelLedger``, ``Optimization`` and ``Report`` are
reached only through the trainer's own methods, and stay unexported.
"""

import abc
import inspect
import json
import math
import pickle
import random
import socket
import subprocess
import time
import traceback
import unicodedata
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from functools import partial, wraps
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Self, cast, final

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from train4all._dashboard import Dashboard, DashboardConfig, PhaseSpec
from train4all._trainer.checkpoint import Checkpoint
from train4all._trainer.metrics import MetricStore
from train4all._trainer.models import ModelLedger, ModuleSpec
from train4all._trainer.notice import Notice
from train4all._trainer.optimization import (
    Optimization,
    Scheduler,
    SchedulerInterval,
    validate_accumulation_steps,
    validate_amp,
)
from train4all._trainer.phase import Phase, schedule_summary
from train4all._trainer.report import Report
from train4all._utils import (
    DEFAULT_KEY_WIDTH,
    TIMESTAMP_FORMAT,
    GpuProbe,
    LogLevel,
    MetricTable,
    TrainerLogger,
    UnifiedLogger,
    copy_dir,
    copy_file,
    cuda_index,
    empty_cuda_cache,
    env_summary,
    get_metric_plot_filename,
    gpu_temperature,
    remove_dir,
    replace_dict_keys,
    write_json,
)

__all__ = ["BaseTrainer"]


def _require_setup[F: Callable[..., Any]](func: F) -> F:
    """Ensure ``setup()`` has been called before the decorated method runs."""
    @wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        self.ensure_setup()
        return func(self, *args, **kwargs)
    return wrapper  # type: ignore[return-value]


class BaseTrainer(abc.ABC):
    """
    Generic, extensible training framework for PyTorch models.

    Subclass this and implement:
        - ``setup()``
        - ``compute_loss()``
        - ``compute_metrics()``

    Optionally override ``compute_test_metrics()`` to report heavier, test-only
    metrics during the final evaluation, or ``get_batch_weight()`` to change how
    per-step metrics are weighted when averaged over an epoch.

    An epoch is whatever sequence of :class:`~train4all.Phase` objects you hand to
    :meth:`train` — the loop has no built-in notion of "train" or "val" beyond the
    names you give them::

        trainer.train(
            Phase("train", train_loader, training=True),
            Phase("val", val_loader),
        )

    Args:
        num_epochs: Total number of training epochs. Required by ``train()``;
            leave unset (``None``) to only evaluate (``test()``) or inspect checkpoints.
        batch_size: Batch size (informational; not used internally).
        learning_rate: Learning rate(s) forwarded to the optimizer in ``setup()``.
            A scalar covers every parameter; a dict keyed by model name gives
            ``set_optimizer(OptimizerClass)`` one param group per model. ``None``
            (default) sets no rate — leave it unset for learning-rate-free
            optimizers (e.g. Prodigy, D-Adaptation, Schedule-Free), which then
            keep ``learning_rate`` out of the saved config.
        max_grad_norm: Clip the global gradient norm to this value before each
            optimizer step. Disabled when ``None``. Gradients are unscaled
            first, so this is correct under fp16 AMP as well.
        accumulation_steps: Accumulate gradients over this many steps before
            each optimizer update, simulating a larger effective batch with no
            extra memory. Gradients are normalized as the weighted mean
            ``Σ wᵢ∇Lᵢ / Σ wᵢ`` with per-batch weights ``wᵢ`` from
            ``get_batch_weight`` — keep those equal to the loss's denominator
            (e.g. token count for per-token losses) so variable-length batches
            are not mis-weighted. Defaults to ``1`` (update every step; the
            weight is then unused).
        amp: Automatic mixed precision. ``None`` (default) auto-enables bf16 on
            CUDA and is a no-op elsewhere; an explicit ``True``/``"bf16"``/
            ``"fp16"`` is warned about when the device is not CUDA, and
            ``False`` forces the full-precision path used to reproduce a run.
        tf32: Allow TF32 for fp32 matmuls/convolutions on CUDA (Ampere+), and
            enable the cuDNN autotuner. ``None`` (default) auto-enables it only
            when ``seed`` is unset — speed when not reproducing, full precision
            when you are. ``True``/``False`` force it on/off. CUDA-only; a no-op
            on CPU/MPS. Independent of and complementary to ``amp``.
        patience: Early-stopping patience (epochs without improvement). Disabled if ``None``.
        monitor: Metric name that drives best-checkpoint selection and early
            stopping. Defaults to ``"loss"``. Read each epoch from the phase named
            by ``monitor_phase``.
        monitor_mode: ``"min"`` to treat lower ``monitor`` values as better
            (e.g. loss) or ``"max"`` for higher-is-better metrics (e.g. accuracy, F1).
        monitor_phase: Name of the phase the ``monitor`` metric is read from.
            Defaults to ``"val"`` — but it is just a name, so any phase in the
            schedule can drive selection and early stopping.
        device: Device string (e.g. ``"cuda"``, ``"cuda:1"``, ``"mps"``, ``"cpu"``).
            Auto-detected when ``None`` — prefers CUDA, then MPS, then CPU.
            On a multi-GPU machine, select a specific GPU with ``"cuda:<index>"``.
        seed: Random seed for reproducibility. Disabled if ``None``.
        run_dir: Output directory for checkpoints, metrics, logs, and plots.
        run_snapshot_dir: Directory for a lightweight snapshot copy of ``run_dir``.
            Snapshotting is disabled when ``None``.
        run_snapshot_exclude: Top-level entry names left out of every snapshot —
            e.g. ``["checkpoints"]`` to mirror only the metrics and plots.
            ``None`` (default) excludes nothing. What a mirror leaves behind is a
            standing property of the run, so it is configured here rather than
            only at a call site: the per-epoch mirror ``train()`` takes is
            unattended, and could otherwise never be anything but complete.
            :meth:`snapshot_run` overrides it for a single call.
        resume: Resume from the latest checkpoint at the start of training. With
            none to resume from, the run starts fresh; one that exists but cannot be
            read — another train4all's checkpoint format included — is an error
            rather than a silent restart.
        save_every: Save a periodic checkpoint every *N* epochs.
        record_step_metrics: Record per-step metrics. The master switch; each
            phase decides whether it takes part (see ``Phase.record_steps``,
            which defaults to the training phases).
        step_metric_names: Step metric names to record. ``None`` records all.
        progress_bar: Show tqdm progress bars during epoch iteration.
        progress_bar_metrics: Metric names shown in the tqdm postfix. ``None`` hides all
            metrics; GPU memory is always shown on CUDA regardless.
        debug: Enable debug-level logging (forwarded to the logger).
        logger: Any object satisfying the :class:`TrainerLogger` protocol.
            A default ``UnifiedLogger`` is created if ``None``.
        dashboard: The live web dashboard. ``True`` enables it with the default
            settings; a :class:`DashboardConfig` enables it with those settings.
            ``False`` (default) leaves it off. The page belongs to :meth:`train`,
            which opens and closes it: a loop of your own (:meth:`prepare_run`,
            :meth:`epoch_iterator`) gets no page.
        notify: Called once, with a :class:`Notice`, when a run that
            :meth:`train` started is over — however it ended: finished, stopped
            early, failed, or interrupted. (A call that finds the run already
            complete starts nothing, and announces nothing.) The trainer knows
            *when* a run is over and *what* happened; where that should go is
            yours to say, so this is a function rather than an address::

                notify=lambda n: requests.post("https://ntfy.sh/my-topic", data=n.body,
                                               headers={"Title": n.title}, timeout=10)

            The notice is a ``title`` and a ``body`` — a subject and a mail, a
            push title and its message — and ``str(notice)`` is both. Anything
            that takes them will do: a push service, a chat webhook, ``smtplib``,
            ``print``. It runs in the training process, so it reaches you with the
            browser closed and the dashboard off. An exception it raises is
            reported as a warning and goes no further: a notification that fails
            must not take the run, or the run's own error, with it.
    """

    # The output layout — where a run's files go. Public: override in a subclass
    # to change it. Each is a plain name, and no two that share a directory may
    # be the same (see ``_validate_layout``).

    # ── Output layout: subdirectories of ``run_dir`` ──────────────────────────
    CHECKPOINTS_DIRNAME: str = "checkpoints"
    METRICS_DIRNAME: str     = "metrics"
    PLOTS_DIRNAME: str       = "plots"

    # ── Output layout: file names ─────────────────────────────────────────────
    LOG_FILENAME: str    = "log.txt"
    CONFIG_FILENAME: str = "config.json"

    # ── Checkpoint file stems ─────────────────────────────────────────────────
    # The on-disk format itself lives in :class:`Checkpoint` (the schema and its
    # version are owned there); these are only the file names under the run.
    LATEST_CHECKPOINT_STEM: str = "latest"
    BEST_CHECKPOINT_STEM: str   = "best"

    # ── Metrics file stems ────────────────────────────────────────────────────
    EPOCH_METRICS_STEM: str = "epoch_metrics"
    STEP_METRICS_STEM: str  = "step_metrics"

    # Internal tunables — not part of the public API, and free to change.

    # ── GPU probe tunables ────────────────────────────────────────────────────
    _GPU_TEMP_WARN_C: int = 85   # warn above this GPU temperature (°C)
    _GPU_MEM_TTL_S: float = 2.0  # cache nvidia-smi memory reads for this long

    # ── Console / display tunables ────────────────────────────────────────────
    # The width itself is owned by ``log_utils`` (see ``DEFAULT_KEY_WIDTH``), so a
    # trainer's tables and a standalone ``Checkpoint.print_summary()`` agree by
    # reference, not by coincidence.
    _KEY_WIDTH: int           = DEFAULT_KEY_WIDTH
    _KEEP_PROGRESS_BAR: bool  = False  # persist tqdm bars after an epoch completes
    _DASH_THROTTLE_S: float   = 0.5    # minimum seconds between dashboard step writes
    _DASH_EXTRA_WAIT_S: float = 0.5    # extra wait after dashboard finalize

    def __init__(
        self,
        num_epochs: int | None = None,
        *,
        batch_size: int | None = None,
        learning_rate: float | dict[str, float] | None = None,
        max_grad_norm: float | None = None,
        accumulation_steps: int = 1,
        amp: bool | Literal["bf16", "fp16"] | None = None,
        tf32: bool | None = None,
        patience: int | None = None,
        monitor: str = "loss",
        monitor_mode: Literal["min", "max"] = "min",
        monitor_phase: str = "val",
        device: str | None = None,
        seed: int | None = None,
        run_dir: Path | str = "run",
        run_snapshot_dir: Path | str | None = None,
        run_snapshot_exclude: list[str] | None = None,
        resume: bool = True,
        save_every: int | None = None,
        record_step_metrics: bool = False,
        step_metric_names: list[str] | None = None,
        progress_bar: bool = True,
        progress_bar_metrics: list[str] | None = None,
        debug: bool = False,
        logger: TrainerLogger | None = None,
        dashboard: bool | DashboardConfig = False,
        notify: Callable[[Notice], None] | None = None,
    ) -> None:
        # Checked before anything below opens a file or touches global state.
        if not isinstance(dashboard, (bool, DashboardConfig)):
            raise TypeError(f"dashboard must be a bool or a DashboardConfig; got {dashboard!r}")
        dash_config = dashboard if isinstance(dashboard, DashboardConfig) else DashboardConfig()
        self._validate_layout(dash_config)
        amp = validate_amp(amp)
        accumulation_steps = validate_accumulation_steps(accumulation_steps)

        # ── Training / optimization ───────────────────────────────────────────
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self._tf32 = tf32

        # ── Early stopping / monitoring ───────────────────────────────────────
        self.patience = patience
        self.monitor = monitor
        self._monitor_mode = self._validate_monitor_mode(monitor_mode)
        self.monitor_phase = monitor_phase

        # ── Device / reproducibility ──────────────────────────────────────────
        self.device = torch.device(device or (
            "cuda" if torch.cuda.is_available() else
            "mps"  if torch.backends.mps.is_available() else
            "cpu"
        ))
        # On a multi-GPU machine, make the explicitly chosen GPU the process
        # default too, so stray ``device="cuda"`` allocations land on it.
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device)
        self.seed = seed

        # ── Persistence ───────────────────────────────────────────────────────
        self._run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._checkpoints_dir = self.run_dir / self.CHECKPOINTS_DIRNAME
        self._metrics_dir     = self.run_dir / self.METRICS_DIRNAME
        self._plots_dir       = self.run_dir / self.PLOTS_DIRNAME
        self.run_snapshot_dir = Path(run_snapshot_dir) if run_snapshot_dir else None
        self.run_snapshot_exclude = run_snapshot_exclude
        self.resume = resume
        self.save_every = save_every

        # ── Metric recording ──────────────────────────────────────────────────
        self.record_step_metrics = record_step_metrics
        self.step_metric_names = step_metric_names

        # ── Display / logging ─────────────────────────────────────────────────
        self.progress_bar = progress_bar
        self.progress_bar_metrics = progress_bar_metrics
        self._debug = debug
        self.logger = logger or self._create_default_logger()
        if notify is not None and not callable(notify):
            raise TypeError(f"notify must be a function taking the Notice; got {notify!r}")
        self.notify = notify
        # Handed ``self.print`` rather than the logger: the forward reads
        # ``self.logger`` when called, so a logger replaced later still takes effect.
        self._report = Report(self.print, key_width=self._KEY_WIDTH)

        # ── Internal: models ──────────────────────────────────────────────────
        self._models = ModelLedger()
        # The attributes ``set_model(set_attr=True)`` created on the trainer, and the
        # model each was given (see ``_clear_models``).
        self._model_attrs: dict[str, nn.Module] = {}

        # ── Internal: training state ──────────────────────────────────────────
        self._current_epoch: int = 0
        # The pass currently running, or None between passes (see ``_running``).
        self._current_phase: Phase | None = None
        self._best_value: float = self._worst_value()
        self._best_epoch: int | None = None
        self._epochs_no_improve: int = 0

        # ── Internal: metrics ─────────────────────────────────────────────────
        self._metrics = MetricStore()
        # Which phase each recorded name currently stands for — the metric tables
        # are keyed by name alone, so this is what lets a name be caught changing
        # hands (see ``_bind_phase_name``).
        self._phase_bindings: dict[str, Phase] = {}
        # The phases of the run ``train()`` was last asked for, or None before it
        # has been: what ``total_steps`` counts.
        self._schedule: tuple[Phase, ...] | None = None
        # Whether ``setup()`` read ``total_steps`` before there was a schedule to
        # count it from (see ``train``).
        self._total_steps_missed: bool = False

        # ── Internal: misc state ──────────────────────────────────────────────
        self._setup_done: bool = False
        self._cache: dict[str, Any] = {}
        self._ckpt_excludes: set[str] = set()
        self._ckpt_extras: dict[str, Any] = {}
        self._env_extras: dict[str, Any] = {}
        self._last_dash_write: float = -math.inf  # on the monotonic clock
        self._run_started_mono: float = time.monotonic()  # reset when ``train()`` starts a run
        self._dash_skipped: dict[str, Any] | None = None

        # ── Internal: GPU-memory probe ────────────────────────────────────────
        # The probe owns its own NVML handle and smi cache, so the progress bar
        # never pays an init/shutdown per iteration (see ``_utils.system``).
        self._gpu = GpuProbe(self._cuda_index, ttl_s=self._GPU_MEM_TTL_S)

        # ── Internal: optimization / TF32 (depends on the attributes set above) ─
        # The optimizer, the scheduler, AMP, and gradient accumulation are the
        # ``Optimization``'s; TF32 resolves to global torch flags, so it keeps
        # nothing. _init_tf32 runs after _reset_seed, whose cuDNN determinism flags
        # it may relax.
        self._optimization = Optimization(
            self.device, amp=amp, accumulation_steps=accumulation_steps,
        )
        if amp and self.device.type != "cuda":
            # An explicit request on any other device is warned about and ignored.
            self.print(
                f"amp={amp!r} was requested but device is '{self.device.type}'; "
                "training in full precision (AMP only applies to CUDA).",
                level="warning",
            )
        self._reset_seed()  # applies self.seed to the RNGs when set
        self._init_tf32()

        # Reproducibility config — only the arguments the caller actually
        # customized (anything left at its default is omitted), so the saved
        # config is minimal and round-trips via :meth:`from_config`.
        self._config: dict[str, Any] = self._customized_config({
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_grad_norm": max_grad_norm,
            "accumulation_steps": accumulation_steps,
            "amp": amp,
            "tf32": tf32,
            "patience": patience,
            "monitor": monitor,
            "monitor_mode": monitor_mode,
            "monitor_phase": monitor_phase,
            "seed": seed,
        })
        # Record the *resolved* device unconditionally (not via the filter
        # above): a raw ``device=None`` would be dropped and re-resolved
        # differently on another host, so pinning it keeps reproduction exact —
        # ``from_config`` then fails loudly on a host that lacks it (pass
        # ``device=`` to retarget).
        self._config["device"] = str(self.device)

        self._dashboard: Dashboard | None = (
            Dashboard(dash_config, self.run_dir) if dashboard is not False else None
        )
        # Tracked even when the dashboard is disabled, so a fresh run can delete a
        # previous run's dashboard files (see ``clear_artifacts``).
        self._dashboard_files: tuple[Path, ...] = (
            self.run_dir / dash_config.filename,
            self.run_dir / dash_config.data_filename,
        )

    # ── Abstract Methods ──────────────────────────────────────────────────────

    @abc.abstractmethod
    def setup(self) -> None:
        """Initialize and register models, optimizers, and schedulers.

        Called once before training or evaluation begins. Use
        ``set_models()``, ``set_optimizer()``, and ``set_scheduler()`` here.

        Example::

            def setup(self):
                self.backbone = Backbone()
                self.classifier = Classifier()
                self.set_models({"backbone": self.backbone, "classifier": self.classifier})
                self.freeze("backbone")
                self.set_optimizer(torch.optim.Adam)  # freeze first: the parameters are read here
        """

    @abc.abstractmethod
    def compute_loss(self, batch: Any) -> torch.Tensor:
        """
        Compute the scalar loss for a batch.

        Intermediate tensors can be cached with ``set_cache()`` for reuse
        inside ``compute_metrics()``. Called for every phase, so where the two
        differ, ``self.training`` tells a gradient pass from an evaluation one and
        ``self.current_phase`` names the pass exactly.

        Args:
            batch: A batch of input data.

        Returns:
            Scalar loss tensor.

        Example::

            def compute_loss(self, batch):
                x, y = batch["input"], batch["target"]
                logits = self.classifier(self.backbone(x))
                self.set_cache("logits", logits.detach())
                return F.cross_entropy(logits, y)
        """

    @abc.abstractmethod
    def compute_metrics(self, batch: Any) -> dict[str, float]:
        """
        Compute evaluation metrics for a batch.

        Args:
            batch: A batch of input data.

        Returns:
            Mapping of metric name to scalar value.

        Example::

            def compute_metrics(self, batch):
                preds = self.get_cache("logits").argmax(dim=1)
                acc = (preds == batch["target"]).float().mean().item()
                return {"accuracy": acc}
        """

    def compute_test_metrics(self, batch: Any) -> dict[str, float]:
        """
        Compute evaluation metrics for the final test phase.

        The metric function the ``test(loader)`` shorthand gives the phase it builds.
        Final evaluation runs once, so it can afford heavier, report-only metrics
        (AUC, per-class F1, calibration, confusion matrices, …) that would be
        wasteful every epoch. The default delegates to ``compute_metrics``, so test
        mirrors validation until you override it.

        Nothing routes here by phase name, and no entry point injects it — this is
        simply the default the shorthand reaches for, and any phase can carry it
        (or any other metric function) explicitly::

            Phase("audit", audit_loader, metric_fn=self.compute_test_metrics)

        Args:
            batch: A batch of test data.

        Returns:
            Mapping of metric name to scalar value.

        Example::

            def compute_test_metrics(self, batch):
                metrics = self.compute_metrics(batch)  # reuse the shared metrics
                metrics["auc"] = roc_auc_score(...)    # plus report-only extras
                return metrics
        """
        return self.compute_metrics(batch)

    def get_batch_weight(self, batch: Any) -> int:
        """
        Return the weight of ``batch`` for metric averaging and gradient
        accumulation.

        Metrics are averaged as ``Σ(metric × weight) / Σweight`` across the
        steps in an epoch. When ``accumulation_steps > 1`` the same weight also
        normalizes the accumulated gradient; with ``accumulation_steps == 1``
        the weight affects only metric averaging, not the gradient.

        The weight must equal the denominator the per-batch loss was divided by
        — only then does the accumulated gradient reconstruct the true mean over
        the effective batch (and the reported loss become a true weighted mean);
        a mismatched weight biases both. The default is the sample count, which
        fits a per-sample mean loss.

        For a language/vision-language model whose loss is a mean over the
        supervised tokens, that denominator is the ``labels != -100`` count —
        *not* ``attention_mask.sum()``, since prompt/image tokens are masked out
        of the loss and so are absent from its denominator.

        Args:
            batch: The current batch.

        Returns:
            A positive integer weight.

        Example::

            def get_batch_weight(self, batch):
                # HF LM/VLM loss is a mean over labels != -100; weight must match.
                return int((batch["labels"] != -100).sum())
        """
        return self._batch_size(batch)

    # ── Lifecycle Hooks ───────────────────────────────────────────────────────

    def on_set_training_mode(self, training: bool) -> None:
        """
        Called whenever the training or evaluation mode is toggled.

        Args:
            training: ``True`` when switching to training mode, ``False`` for evaluation.
        """

    def on_after_backward(self) -> None:
        """Called immediately after ``loss.backward()``, before gradient unscaling
        and clipping.

        Under fp16 AMP the gradients are still scaled by the loss-scale factor
        at this point; use :meth:`on_before_optimizer_step` for the unscaled,
        post-clip view.
        """

    def on_before_optimizer_step(self) -> None:
        """Called after backward (and gradient unscaling/clipping) and immediately
        before the optimizer step, while gradients are populated.

        Useful for gradient inspection, logging gradient norms, or applying a
        custom clipping/regularization scheme beyond ``max_grad_norm``.
        """

    def on_run_start(self) -> None:
        """Called once immediately before the main training loop begins."""

    def on_run_end(self) -> None:
        """Called once immediately after the main training loop ends."""

    def on_exception(self, exc: BaseException) -> None:
        """
        Called when the training loop is aborted by an exception, including
        ``KeyboardInterrupt`` (Ctrl-C). The exception is re-raised afterwards.

        No checkpoint is saved automatically — a mid-epoch save would persist an
        incomplete state. Override to react to the failure (custom logging,
        alerting, or your own recovery logic).

        Args:
            exc: The exception that aborted training.
        """

    def on_save_checkpoint(self, checkpoint: Checkpoint) -> None:
        """
        Called while a full checkpoint is being built, before it is written.

        Attach custom state to persist through ``checkpoint.custom``
        (``checkpoint.custom["ema"] = self.ema.state_dict()``) — the counterpart of
        :meth:`on_load_checkpoint`. Keep it to tensors and plain containers, so the
        file still loads safely. Not called for weights-only saves.

        Args:
            checkpoint: The :class:`Checkpoint` about to be saved.
        """

    def on_load_checkpoint(self, checkpoint: Checkpoint) -> None:
        """
        Called after a full checkpoint has been restored, with the loaded
        :class:`Checkpoint`.

        Read back custom state written in :meth:`on_save_checkpoint` from
        ``checkpoint.custom`` (``checkpoint.custom["ema"]``), or reach for its typed
        accessors. Extras from ``update_checkpoint_extras()`` restore automatically
        (read them via :meth:`get_checkpoint_extras`). Not called for weights-only
        loads.

        Args:
            checkpoint: The :class:`Checkpoint` that was just loaded.
        """

    def on_epoch_start(self, epoch: int) -> None:
        """
        Called at the start of each training-loop epoch.

        Args:
            epoch: Current epoch number (1-based).
        """

    def on_epoch_end(self, epoch: int) -> None:
        """
        Called at the end of each training-loop epoch, after artifacts are saved.

        Args:
            epoch: Current epoch number (1-based).
        """

    def on_phase_start(self, phase: Phase, epoch: int | None) -> None:
        """
        Called at the start of every phase, training or evaluation.

        The step cache has been cleared before this hook fires. The phase carries
        its own context — ``phase.name``, ``phase.loader``, ``phase.training`` —
        so a hook can branch on what the pass actually is rather than on its name.

        Args:
            phase: The phase about to run.
            epoch: Current epoch number, or ``None`` when called outside the training loop.
        """

    def on_phase_end(
        self, phase: Phase, epoch: int | None, metrics: dict[str, float],
    ) -> None:
        """
        Called at the end of every phase, training or evaluation.

        Epoch metrics for the completed phase are already recorded and accessible
        via :meth:`get_epoch_metrics` when this hook fires.

        Args:
            phase: The phase that just ran.
            epoch: Current epoch number, or ``None`` when called outside the training loop.
            metrics: Aggregated metrics computed during the phase.
        """

    def on_step_start(self, phase: Phase, step: int | None, batch: Any) -> None:
        """
        Called at the start of every step.

        Args:
            phase: The phase this step belongs to.
            step: 1-based step index within the current phase, or ``None`` when called
                outside the standard epoch loop.
            batch: The batch about to be processed.
        """

    def on_step_end(
        self, phase: Phase, step: int | None, batch: Any, metrics: dict[str, float],
    ) -> None:
        """
        Called at the end of every step.

        Args:
            phase: The phase this step belongs to.
            step: 1-based step index within the current phase, or ``None`` when called
                outside the standard epoch loop.
            batch: The batch that was just processed.
            metrics: Step metrics from the phase's metric function, plus ``"loss"``.
        """

    # ── Main Training Workflow ────────────────────────────────────────────────

    @final
    def train(self, *phases: Phase) -> None:
        """
        Train the model for the configured number of epochs.

        Each epoch runs *phases* in the order given. The loop knows nothing about
        "train" and "val" beyond the names you choose — the canonical run is::

            trainer.train(
                Phase("train", train_loader, training=True),
                Phase("val", val_loader),
            )

        and a schedule that measures expensive metrics on a slice of the training
        data, every fifth epoch, is the same expression with one more phase::

            trainer.train(
                Phase("train", train_loader, training=True, metric_fn=lambda _: {}),
                Phase("train_eval", train_subset_loader, every=5),
                Phase("val", val_loader),
            )

        Best-checkpoint selection and early stopping read ``monitor`` from the
        phase named by ``monitor_phase`` (``"val"`` by default), taking only the
        value produced *this* epoch — so a monitored phase that sits out an epoch
        (``every > 1``) yields no value rather than a stale one.

        Args:
            *phases: The phases of one epoch, in the order they run. Names must be
                unique.

        Raises:
            ValueError: If ``num_epochs`` was not set, if no phase was given, or
                if two phases share a name.
        """
        num_epochs = self._require_num_epochs()
        self._validate_phases(phases)
        # Before ``prepare_run``: ``setup()`` runs in there, and reads
        # ``total_steps`` off this schedule.
        self._schedule = phases
        self.prepare_run()

        if self.is_run_complete():
            self.print("\n⏹️  Training already completed.\n")
            return

        if self.should_stop_early():
            self.print("\n⏹️  Early stopping condition already met. No training will run.\n")
            return

        if self._total_steps_missed:
            # ``setup()`` had already run when this call brought the schedule — an
            # earlier ``test()`` or ``load_weights()`` is enough — so whatever it
            # sized from ``total_steps`` was sized from ``None``.
            self.print(
                "setup() ran before train() was called, so total_steps was None when "
                "setup() read it. Anything sized from it (a per-step scheduler) was "
                "built without it; call clear_setup() before train() to build it "
                "again, with the schedule known.",
                level="warning",
            )

        self._print_schedule_summary(*phases)
        self._dash_init(phases)

        # Two clocks: the wall clock says *when* the run started, the monotonic one
        # measures how long it took — a wall-clock difference is wrong by however
        # much that clock was adjusted meanwhile (NTP, daylight saving).
        start_time = datetime.now()
        self._run_started_mono = time.monotonic()
        self.print(f"\n🚀 Training started at {start_time.strftime(TIMESTAMP_FORMAT)}\n")
        if self._dashboard:
            self._dashboard.mark_started(start_time)
        with self._announcing_failure(start_time, num_epochs):
            self.on_run_start()

        # ``BaseException`` so a KeyboardInterrupt (Ctrl-C) also reaches
        # ``on_exception`` before propagating. No checkpoint is written here: a
        # mid-epoch save would persist an incomplete state, so recovery is left
        # to the hook (which is a no-op by default).
        try:
            for epoch, _ in self.epoch_iterator():
                self.print(f"\n── Epoch {epoch} / {num_epochs}\n")
                self.on_epoch_start(epoch)

                # This epoch's results only. The monitor is read from here rather
                # than from the recorded history, so a phase skipped by ``every``
                # reports nothing instead of re-reporting its last value.
                results: dict[str, dict[str, float]] = {}
                for phase in phases:
                    if not phase.runs_at(epoch):
                        continue
                    results[phase.name] = self._execute_phase(phase, epoch=epoch)
                    self.print_metrics(results[phase.name], phase.name)

                monitor_value = results.get(self.monitor_phase, {}).get(self.monitor)
                self.finalize_epoch(monitor_value)
                self.save_artifacts()
                # Mirror the run once the epoch's artifacts are on disk, so the copy
                # is always a complete epoch. A no-op unless ``run_snapshot_dir`` is
                # set — but when it is, this is what makes the setting mean anything.
                # Bare on purpose: an unattended call can carry no policy of its own,
                # so the mirror's shape is the trainer's (``run_snapshot_exclude``).
                self.snapshot_run()
                self._dash_update()
                self.on_epoch_end(epoch)

                if self.should_stop_early():
                    self.print(f"⏹️  Early stopping triggered at epoch {epoch}.\n")
                    break

                self.print()
        except BaseException as exc:
            # ``finally``: a hook that itself raises must not cost the run its
            # last word — the page and the notice still say what ended it.
            try:
                self.on_exception(exc)
            finally:
                self._dash_finalize(exc)
                self._notify(start_time, num_epochs, error=exc)
            raise

        with self._announcing_failure(start_time, num_epochs):
            self.on_run_end()
        duration = self._run_elapsed()
        # The run is over, and it finished: what is left is housekeeping.
        # ``finally``: if closing the page or releasing the cache raises — a Ctrl-C
        # in the page's last wait is enough — the notice still goes out, and still
        # says the run finished.
        try:
            self._dash_finalize()
            empty_cuda_cache()
            self.print(f"\n✅ Training completed. Duration: {str(duration).split('.')[0]}\n")
        finally:
            self._notify(start_time, num_epochs)

    @final
    @_require_setup
    def test(
        self,
        phase: Phase | DataLoader,
        *,
        use_best: bool = False,
    ) -> dict[str, float]:
        """
        Evaluate the model once, outside the training loop.

        The final evaluation is one ordinary phase — nothing here is a special
        case — so it is spelled in the same vocabulary as :meth:`train`. Passing a
        DataLoader is shorthand for the canonical test phase::

            trainer.test(test_loader)
            trainer.test(Phase("test", test_loader,
                               metric_fn=self.compute_test_metrics))  # the same

        Pass a :class:`~train4all.Phase` to say anything the shorthand cannot —
        most of all a name, since the name is what the metrics, the plots, and the
        exports are filed under. Two test sets need two names, or their curves
        silently concatenate under one::

            trainer.test(Phase("test_id",  id_loader,  metric_fn=self.compute_test_metrics))
            trainer.test(Phase("test_ood", ood_loader, metric_fn=self.compute_test_metrics))

        A phase you pass means exactly what it means everywhere else — nothing is
        injected into it, so ``metric_fn=None`` is the trainer's ``compute_metrics``
        as always. ``compute_test_metrics`` is what the *shorthand* reaches for, not
        a rule this method applies.

        Args:
            phase: The phase to evaluate, or a DataLoader for the canonical test
                phase (named ``"test"``, carrying ``compute_test_metrics``).
            use_best: Load the best **weights** before evaluating. Only the
                weights are loaded — evaluation never restores the training
                state or metric history, so it cannot rewind the epoch counter
                or truncate the recorded metrics to the best epoch (use
                :meth:`load_best_checkpoint` to deliberately rewind to best).

        Returns:
            Mapping of metric name to value.
        """
        if isinstance(phase, DataLoader):
            phase = Phase("test", phase, metric_fn=self.compute_test_metrics)

        if use_best:
            self.print()
            self.load_best_weights()

        self.print(f"\n── {phase.name.capitalize()} Epoch\n")
        metrics = self._execute_phase(phase)
        self.print_metrics(metrics, phase.name)
        # Terminal operation, like the end of ``train()`` — release cached
        # blocks now that no further epochs depend on allocator reuse.
        empty_cuda_cache()
        return metrics

    @final
    @_require_setup
    def execute_phase(
        self,
        phase: Phase,
        *,
        epoch: int | None = None,
        print_metrics: bool = False,
    ) -> dict[str, float]:
        """
        Run one phase to completion, outside the training loop.

        The building block :meth:`train` is made of — reach for it to drive your
        own loop while keeping the trainer's metric aggregation, checkpointing,
        hooks, AMP, and gradient accumulation.

        Args:
            phase: The phase to run.
            epoch: Epoch number, used for hook callbacks.
            print_metrics: Print aggregated metrics after the phase.

        Returns:
            Aggregated metrics for the phase.
        """
        metrics = self._execute_phase(phase, epoch=epoch)
        if print_metrics:
            self.print_metrics(metrics, phase.name)
        return metrics

    @final
    @_require_setup
    def execute_step(
        self,
        batch: Any,
        phase: Phase,
        *,
        step: int | None = None,
        print_metrics: bool = False,
    ) -> dict[str, float]:
        """
        Run one step on a single batch.

        Args:
            batch: Batch of data.
            phase: The phase this step belongs to. Only its ``training`` flag and
                metric function are consulted; its loader is not iterated.
            step: 1-based step index for hook and dashboard bookkeeping. In a
                training phase it also drives gradient accumulation — the
                optimizer updates every ``accumulation_steps`` steps.
            print_metrics: Print computed metrics after the step.

        Returns:
            Metrics computed for the step.
        """
        metrics = self._execute_step(batch, phase, step=step)
        if print_metrics:
            self.print_metrics(metrics, phase.name)
        return metrics

    @property
    def current_phase(self) -> Phase | None:
        """The phase currently running, or ``None`` between passes.

        Every pass enters through one place, so this is what a method that is handed
        no phase — ``compute_loss``, ``compute_metrics``, ``get_batch_weight``, and
        the hooks that take neither a phase nor a mode — can read to learn what it is
        part of. The :class:`Phase` remains the only source of truth; the trainer
        records which one is live and nothing more, so this can never drift from the
        ``phase`` the surrounding hooks are given.

        Read-only: a pass is marked by whatever runs it. Assigning to it raises.
        """
        return self._current_phase

    @property
    def training(self) -> bool:
        """Whether the pass currently running computes gradients — the ``training`` of
        :attr:`current_phase`, and ``False`` between passes.

        The question ``nn.Module.training`` answers, asked of the trainer: it is the
        *pass* that trains or evaluates, not the epoch, so this says nothing about
        whether a training loop is in progress (see :meth:`is_run_complete`)::

            def compute_loss(self, batch):
                x, y = batch
                if self.training:            # augment the training pass only
                    x = self.augment(x)
                return F.cross_entropy(self.net(x), y)
        """
        return self._current_phase is not None and self._current_phase.training

    @property
    def current_epoch(self) -> int:
        """The 1-based epoch in progress, or the last one completed; ``0`` before the first."""
        return self._current_epoch

    @property
    def best_epoch(self) -> int | None:
        """The epoch that achieved :attr:`best_value`, or ``None`` before any has."""
        return self._best_epoch

    @property
    def best_value(self) -> float | None:
        """The best ``monitor`` value seen so far, or ``None`` before any has been recorded."""
        return None if self._best_epoch is None else self._best_value

    @property
    def optimizer(self) -> Optimizer | None:
        """The optimizer :meth:`set_optimizer` registered, or ``None`` before ``setup()``."""
        return self._optimization.optimizer

    @property
    def scheduler(self) -> LRScheduler | ReduceLROnPlateau | None:
        """The scheduler :meth:`set_scheduler` registered, or ``None`` when there is none."""
        return self._optimization.scheduler

    # Constructor arguments the trainer resolved once, at construction: what was
    # derived from them (the AMP state, the global TF32 flags, the files already
    # under ``run_dir``, the logger's level) would not follow a later assignment,
    # so they are read-only.

    @property
    def total_steps(self) -> int | None:
        """The optimizer updates in the whole run, or ``None`` when unknown. Read-only.

        What a scheduler that advances per step is sized by (see
        :meth:`set_scheduler`). Counted from the phases given to :meth:`train`: over
        all ``num_epochs``, each training phase contributes its loader's length
        divided by ``accumulation_steps``, rounded up, for every epoch it runs in
        (``every``). It is the whole run's count — the same on a resumed run, and
        not shortened by early stopping.

        ``None`` when it cannot be counted: a training phase's loader has no length,
        or :meth:`train` has not been called yet — ``setup()`` also runs for
        ``test()``, for ``load_weights()``, and under a loop of your own, none of
        which carry a schedule.
        """
        if self._schedule is None or self.num_epochs is None:
            # Noted only while ``setup()`` has yet to finish — the one reader whose
            # result outlives the read (see ``train``). A later read from outside
            # leaves the note as it is.
            if not self._setup_done:
                self._total_steps_missed = True
            return None
        total = 0
        for phase in self._schedule:
            if not phase.training:
                continue
            try:
                num_steps = len(phase.loader)
            except TypeError:
                return None
            total += math.ceil(num_steps / self.accumulation_steps) * (self.num_epochs // phase.every)
        return total

    @property
    def accumulation_steps(self) -> int:
        """The number of steps gradients are accumulated over. Read-only."""
        return self._optimization.accumulation_steps

    @property
    def amp(self) -> bool | Literal["bf16", "fp16"] | None:
        """The ``amp`` argument as given to the constructor. Read-only."""
        return self._optimization.amp

    @property
    def tf32(self) -> bool | None:
        """The ``tf32`` argument as given to the constructor. Read-only."""
        return self._tf32

    @property
    def monitor_mode(self) -> Literal["min", "max"]:
        """``"min"`` or ``"max"`` — which direction of ``monitor`` is better. Read-only."""
        return self._monitor_mode

    @property
    def run_dir(self) -> Path:
        """The output directory of this run. Read-only."""
        return self._run_dir

    @property
    def debug(self) -> bool:
        """Whether debug-level logging was requested. Read-only."""
        return self._debug

    # ── Setup & State ─────────────────────────────────────────────────────────

    @final
    def prepare_run(self) -> None:
        """Prepare the trainer for a new run.

        When not resuming, first resets the in-memory state (see
        :meth:`reset_trainer`) and clears any previous run artifacts (see
        :meth:`clear_artifacts`), so a fresh run inherits neither stale state nor
        stale files. A run with nothing to resume from applies the ``seed`` again
        either way, so it starts from this trainer's seed rather than from whatever
        seeded the process last. Then prints the environment summary, saves the
        config, calls ``ensure_setup()``, optionally resumes from the latest
        checkpoint, and prints model and optimization summaries.
        """
        if not self.resume:
            # A fresh run must be fresh in memory as well as on disk — otherwise a
            # reused trainer keeps its epoch counter, metrics, and already-built
            # models (skipping training as "already completed" or continuing the
            # old models). Reset state, then clear the directory, so the two agree.
            self.reset_trainer()
            self.clear_artifacts()
        elif not self.has_latest_checkpoint():
            # Nothing to resume: this is a first run too. The RNGs are global, so the
            # seed applied at construction is gone as soon as another trainer is
            # built — without this, the trainer built first would train on the seed
            # of the one built last.
            self._reset_seed()
        self._print_env_summary()
        self.save_config()
        self._print_config()
        self.ensure_setup()

        if self.resume and self.has_latest_checkpoint():
            # ``required``: a run told to resume must not quietly start over because
            # the file it was to resume from could not be read.
            self._load_checkpoint(
                self.get_latest_checkpoint_path(), "💾 Loading latest checkpoint", required=True,
            )

        self._print_model_summary()
        self._print_optimization_summary()
        self._print_status()

    @final
    def ensure_setup(self) -> None:
        """Call ``setup()`` exactly once; subsequent calls are no-ops."""
        if not self._setup_done:
            self._total_steps_missed = False
            self.setup()
            self._setup_done = True

    @final
    def clear_setup(self) -> None:
        """Discard all resources created by ``setup()``.

        Clears models, optimizer, and scheduler — and the ``self.<name>``
        attributes ``set_model(set_attr=True)`` created — and marks setup as
        incomplete so the next call to ``ensure_setup()`` rebuilds them.
        """
        self._clear_models()
        self._optimization.clear()
        self._setup_done = False

    @final
    def reset_trainer(self) -> None:
        """Reset the trainer to its freshly constructed state.

        Composes the individual resets — setup (:meth:`clear_setup`), training
        progress (:meth:`_reset_progress`), metrics (:meth:`clear_metrics`),
        and the step cache (:meth:`clear_cache`) — then rewinds the
        reproducibility sources that do not reset on their own, so a subsequent
        ``train()`` faithfully repeats the first. User-set checkpoint and
        environment extras are configuration, not training state, and are kept.
        """
        self.clear_setup()
        self._reset_progress()
        self.clear_metrics()
        self.clear_cache()
        # The RNGs and the scaler's fp16 loss scale would otherwise carry over;
        # the transient cycle weight / _last_dash_write / _dash_skipped reset on use.
        self._reset_seed()
        self._optimization.reset_scaler()

    def _reset_seed(self) -> None:
        """Apply the configured ``seed`` to the Python, NumPy, and Torch RNGs.

        Called from ``__init__``, from :meth:`reset_trainer`, and at the start of
        a run that has no checkpoint to resume from (see :meth:`prepare_run`), so
        every fresh run begins from the same RNG state; on CUDA it also re-pins the
        deterministic cuDNN flags. A no-op when no ``seed`` was set.
        """
        if self.seed is None:
            return
        seed = self.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        elif self.device.type == "mps":
            torch.mps.manual_seed(seed)

    @final
    def clear_artifacts(self) -> None:
        """Delete this run's checkpoints, metrics, plots, and dashboard files from
        ``run_dir``.

        Removes only the trainer-owned artifacts — ``config.json``, the log, and
        any user files in ``run_dir`` are left untouched — for a clean slate. A
        no-op (and silent) when none of them exist. ``prepare_run`` calls
        this automatically when ``resume=False``.
        """
        dirs = (self._checkpoints_dir, self._metrics_dir, self._plots_dir)
        if not any(p.exists() for p in (*dirs, *self._dashboard_files)):
            return
        for directory in dirs:
            remove_dir(directory)
        for file in self._dashboard_files:
            file.unlink(missing_ok=True)
        self.print("🧹 Cleared previous run artifacts (checkpoints, metrics, plots, dashboard).")

    # ── Epoch Control ─────────────────────────────────────────────────────────

    @final
    def epoch_iterator(self) -> Iterator[tuple[int, int]]:
        """
        Yield ``(current_epoch, num_epochs)`` for each training epoch.

        Automatically increments the internal epoch counter. The piece a loop of
        your own is built around — a loop that keeps the trainer's phases, metrics
        and checkpoints, but not what :meth:`train` itself owns: the dashboard,
        ``notify``, and the ``on_run_start`` / ``on_run_end`` / ``on_exception`` /
        ``on_epoch_start`` / ``on_epoch_end`` hooks are not fired for it.

        Raises:
            ValueError: If ``num_epochs`` was not set on the trainer.
        """
        num_epochs = self._require_num_epochs()
        while self._current_epoch < num_epochs:
            self._current_epoch += 1
            yield self._current_epoch, num_epochs

    @final
    def finalize_epoch(self, monitor_value: float | None = None) -> None:
        """
        Update early-stopping state and step a per-epoch scheduler.

        Must be called *after* computing metrics and *before* saving
        checkpoints, as checkpoint decisions depend on the updated state.

        Args:
            monitor_value: The epoch's ``monitor`` metric from the validation
                phase, or ``None`` if validation was not performed.
        """
        self._update_early_stopping(monitor_value)
        self._step_scheduler(monitor_value)

    def _reset_progress(self) -> None:
        """Reset the epoch counter, best-metric tracking, and early-stopping counters."""
        self._current_epoch = 0
        self._best_value = self._worst_value()
        self._best_epoch = None
        self._epochs_no_improve = 0

    @final
    def is_run_complete(self) -> bool:
        """Return ``True`` if the epoch counter has reached ``num_epochs``.

        Always ``False`` when ``num_epochs`` is unset, since no training is configured.
        """
        return self.num_epochs is not None and self._current_epoch >= self.num_epochs

    def _is_best_epoch(self) -> bool:
        """Return ``True`` if the current epoch achieved the best ``monitor`` value."""
        return self._current_epoch == self._best_epoch

    @final
    def should_stop_early(self) -> bool:
        """Return ``True`` if the early-stopping patience has been exhausted."""
        return self.patience is not None and self._epochs_no_improve >= self.patience

    # ── Model / Optimizer / Scheduler ─────────────────────────────────────────

    @final
    def set_models(
        self,
        models: dict[str, nn.Module],
        *,
        overwrite: bool = True,
        set_attr: bool = False,
        compile: bool = False,
    ) -> None:
        """
        Register multiple models, moving each to the training device.

        Args:
            models: Mapping of name to model instance.
            overwrite: Replace any existing entry with the same name.
            set_attr: Also assign each model as ``self.<name>``.
            compile: Compile each model in place with ``torch.compile()`` (PyTorch 2.0+).
        """
        for name, model in models.items():
            self.set_model(name, model, overwrite=overwrite, set_attr=set_attr, compile=compile)

    @final
    def set_model(
        self,
        name: str,
        model: nn.Module,
        *,
        overwrite: bool = True,
        set_attr: bool = False,
        compile: bool = False,
    ) -> None:
        """
        Register a single model, moving it to the training device.

        Args:
            name: Model name.
            model: Model instance.
            overwrite: Replace an existing entry with the same name.
            set_attr: Also assign the model as ``self.<name>``. The name must be
                free: an attribute the trainer already has under it — a method, a
                property, anything other than this model or the model registered
                under that name — is never replaced.
            compile: Compile the model in place with ``torch.compile()``
                (PyTorch 2.0+) for graph-level optimizations. The registered
                module itself is compiled, so any reference to it runs the
                optimized graph and checkpoints keep their original keys.

        Raises:
            ValueError: If ``set_attr=True`` and ``self.<name>`` already exists and
                is neither *model* nor the model registered as *name*.
        """
        if not overwrite and name in self._models:
            return
        if set_attr and hasattr(self, name):
            current, registered = getattr(self, name), self._models.get(name)
            if current is not model and (registered is None or current is not registered):
                raise ValueError(
                    f"set_model({name!r}, set_attr=True) would replace the trainer's own "
                    f"attribute {name!r}. Register the model under another name, or pass "
                    "set_attr=False."
                )
        # Moved here rather than in the ledger, and only past the guard above: where a
        # model runs is the trainer's decision, and a skipped call moves nothing.
        model = model.to(self.device)
        self._models.register(name, model, compile=compile)
        if set_attr:
            # The attribute is the trainer's to remove later only if this method made
            # it: either the name was free, or it still holds what an earlier call put
            # there. One the caller assigned themselves stays theirs.
            created = not hasattr(self, name) or self._model_attrs.get(name) is getattr(self, name)
            setattr(self, name, model)
            if created:
                self._model_attrs[name] = model

    def _clear_models(self) -> None:
        """Remove all registered models, and the attributes ``set_attr`` created for them."""
        for name, model in self._model_attrs.items():
            # Only while it still holds what ``set_model`` put there: a name
            # reassigned since is the caller's, and is left alone.
            if self.__dict__.get(name) is model:
                delattr(self, name)
        self._model_attrs.clear()
        self._models.clear()

    @final
    def set_optimizer(
        self,
        optimizer: Optimizer | Callable[..., Optimizer],
        *,
        targets: ModuleSpec | None = None,
        exclude_targets: ModuleSpec | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Set the optimizer, ready-made or built here from its class.

        Given a class (or any callable returning an optimizer), the trainer supplies
        what it already knows: the trainable parameters of the selected models, and
        ``learning_rate`` as ``lr`` — dropped entirely when it is ``None``, so
        learning-rate-free optimizers need no special case, and expanded into one
        param group per model when it is a per-group dict keyed by model name.

        Given an instance, it is stored untouched. That is the escape hatch for
        everything the class form cannot express — hand-built param groups above all.

        Args:
            optimizer: An optimizer instance, or a class to build one from.
            targets: Models whose parameters to optimize. ``None`` includes all
                registered models. Class form only.
            exclude_targets: Models to exclude. Class form only.
            **kwargs: Further arguments for the class (``betas``, ``weight_decay``, …).
                An explicit ``lr`` here overrides ``learning_rate``. Class form only.

        Raises:
            TypeError: An instance was given alongside arguments that only build one,
                or ``targets``/``exclude_targets`` alongside a per-group ``learning_rate``.

        Example::

            self.set_optimizer(torch.optim.AdamW)                     # every trainable parameter
            self.set_optimizer(torch.optim.AdamW, targets="head")     # one model's
            self.set_optimizer(torch.optim.AdamW, weight_decay=0.01)  # extra hyperparameters
            self.set_optimizer(torch.optim.AdamW(param_groups))       # built by hand
        """
        if isinstance(optimizer, Optimizer):
            if targets is not None or exclude_targets is not None or kwargs:
                raise TypeError(
                    "A ready-made optimizer already carries its parameters and "
                    "hyperparameters; targets, exclude_targets, and further arguments "
                    "apply only when building one from its class, e.g. "
                    "set_optimizer(torch.optim.AdamW, targets='head')."
                )
            self._optimization.optimizer = optimizer
            return

        params: list[nn.Parameter] | list[dict[str, Any]]
        defaults: dict[str, Any] = {}
        if isinstance(self.learning_rate, dict):
            if targets is not None or exclude_targets is not None:
                raise TypeError(
                    "A per-group learning_rate already names the models it applies to; "
                    "drop targets/exclude_targets, or pass a scalar learning_rate."
                )
            params = [
                {"params": self.get_trainable_params(name), "lr": lr}
                for name, lr in self.learning_rate.items()
            ]
        else:
            params = self.get_trainable_params(targets, exclude_targets=exclude_targets)
            if self.learning_rate is not None:
                defaults["lr"] = self.learning_rate
        self._optimization.optimizer = optimizer(params, **(defaults | kwargs))

    @final
    def set_scheduler(
        self,
        scheduler: Scheduler | Callable[..., Scheduler],
        *,
        interval: SchedulerInterval = "epoch",
        **kwargs: Any,
    ) -> None:
        """
        Set the learning-rate scheduler, ready-made or built here from its class.

        Given a class (or any callable returning a scheduler), the registered optimizer
        is supplied as its first argument — so ``setup()`` never has to keep the
        optimizer in a local variable just to hand it on. Given an instance, it is
        stored untouched.

        Args:
            scheduler: A scheduler instance, or a class to build one from.
            interval: What the scheduler advances once per. ``"epoch"`` (default)
                steps it at the end of each epoch, in :meth:`finalize_epoch`.
                ``"step"`` steps it after every optimizer update — once per
                ``accumulation_steps`` batches — which is what ``OneCycleLR`` and
                warmup schedules are written for; size those with
                :attr:`total_steps`.
            **kwargs: Further arguments for the class (``T_max``, ``gamma``, …).
                Class form only.

        Raises:
            ValueError: ``interval`` is neither ``"epoch"`` nor ``"step"``, or it is
                ``"step"`` for a ``ReduceLROnPlateau``, whose metric exists once per
                epoch.
            TypeError: An instance was given alongside arguments that only build one.
            RuntimeError: A class was given before ``set_optimizer()``.

        Example::

            self.set_scheduler(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=self.num_epochs)
            self.set_scheduler(
                torch.optim.lr_scheduler.OneCycleLR, interval="step",
                max_lr=0.1, total_steps=self.total_steps,
            )
        """
        self._optimization.set_scheduler(scheduler, interval=interval, **kwargs)

    @final
    def get_trainable_params(
        self,
        targets: ModuleSpec | None = None,
        *,
        exclude_targets: ModuleSpec | None = None,
    ) -> list[nn.Parameter]:
        """
        Return deduplicated trainable parameters from the specified models.

        Args:
            targets: Models to include. ``None`` includes all registered models.
            exclude_targets: Models to exclude from the result.

        Returns:
            List of unique parameters with ``requires_grad=True``.
        """
        return self._models.trainable_params(targets, exclude_targets)

    @final
    def freeze(self, targets: ModuleSpec) -> None:
        """Disable gradients for the specified model(s)."""
        self._models.set_requires_grad(targets, False)

    @final
    def unfreeze(self, targets: ModuleSpec) -> None:
        """Enable gradients for the specified model(s)."""
        self._models.set_requires_grad(targets, True)

    @final
    def reset_parameters(self, targets: ModuleSpec | None = None) -> None:
        """
        Reset parameters of the specified model(s).

        Calls ``reset_parameters()`` on every submodule that implements it;
        submodules without the method are silently skipped.

        Args:
            targets: Models to reset. ``None`` resets all registered models.
        """
        self._models.reset_parameters(targets)

    # ── Checkpoints ───────────────────────────────────────────────────────────

    @final
    def save_artifacts(
        self,
        *,
        metric_names: list[str] | None = None,
        phase_names: list[str] | None = None,
    ) -> None:
        """
        Save checkpoints and export all metric artifacts for the current state.

        Args:
            metric_names: Metrics to include. ``None`` includes all.
            phase_names: Phase names to include. ``None`` includes all.
        """
        # These sub-steps are slow and GIL-holding (torch.save, matplotlib, JSON);
        # pulse the heartbeat between them so a slow one never trips *Offline*.
        self.save_checkpoints()
        self._dash_heartbeat()
        if self._metrics.epoch:
            self.save_epoch_metric_plots(metric_names=metric_names, phase_names=phase_names)
            self.export_epoch_metrics(metric_names=metric_names, phase_names=phase_names)
            self._dash_heartbeat()
        if self._metrics.step:
            self.save_step_metric_plots(metric_names=metric_names, phase_names=phase_names)
            self.export_step_metrics(metric_names=metric_names, phase_names=phase_names)
            self._dash_heartbeat()

    @final
    @_require_setup
    def save_checkpoints(self) -> None:
        """Save the latest, best, and periodic (if configured) checkpoints.

        All three hold the same state, so it is serialized once — into the
        latest checkpoint — and the others are copied from that file. A second
        ``torch.save`` of a large model costs as much as the first; a copy does not.
        """
        checkpoint = self._build_checkpoint()

        latest_path = self.get_latest_checkpoint_path()
        written = self._write_checkpoint(
            latest_path, checkpoint, f"💾 Latest checkpoint saved: {latest_path.name}",
        )
        # ``Checkpoint.save`` is atomic, so a failed write leaves the previous
        # file in place — last epoch's state, not this one's. Without a sound
        # source, serialize again rather than copy a stale file over ``best.pth``.
        source = latest_path if written else None

        if self._is_best_epoch():
            best_path = self.get_best_checkpoint_path()
            self._write_checkpoint(
                best_path, checkpoint, f"🏆 Best checkpoint saved: {best_path.name}", source=source,
            )

        if self.save_every and self._current_epoch % self.save_every == 0:
            epoch_path = self.get_checkpoint_path(f"epoch_{self._current_epoch}")
            self._write_checkpoint(
                epoch_path, checkpoint,
                f"💾 Epoch {self._current_epoch} checkpoint saved: {epoch_path.name}",
                source=source,
            )

    @final
    @_require_setup
    def save_checkpoint(self, path: Path | str) -> None:
        """
        Save a full checkpoint to a specific path.

        Args:
            path: Destination file path.
        """
        path = Path(path)
        self._write_checkpoint(path, self._build_checkpoint(), f"💾 Checkpoint saved: {path.name}")

    @final
    @_require_setup
    def save_weights(self, path: Path | str) -> None:
        """
        Save only model weights to a specific path.

        Args:
            path: Destination file path.
        """
        path = Path(path)
        self._write_checkpoint(
            path, self._build_checkpoint(full=False),
            f"💾 Model weights saved: {path.name}",
        )

    @final
    def backup_checkpoint(self, path: Path | str) -> None:
        """
        Copy a checkpoint file, appending ``.bak`` to the filename.

        Args:
            path: Path to the checkpoint to back up.
        """
        path = Path(path)
        if not path.exists():
            self.print(f"Checkpoint not found, backup skipped: {path.name}", level="warning")
            return
        backup_path = path.with_name(path.name + ".bak")
        copy_file(path, backup_path)
        self.print(f"📦 Backup created: {backup_path.name}")

    @final
    @_require_setup
    def load_checkpoint(
        self,
        path: Path | str,
        *,
        strict: bool = False,
        key_map: dict[str, str] | None = None,
        trusted: bool = False,
    ) -> None:
        """
        Load a full checkpoint (models, optimizer, scheduler, and training state).

        A file that cannot be read loads nothing, and says so in a warning. That
        includes one in another checkpoint format version than this train4all
        writes (:attr:`Checkpoint.VERSION`): it is refused whole rather than loaded
        in part. :meth:`Checkpoint.load` still opens such a file, to inspect it or
        to take its weights by hand.

        Args:
            path: Path to the checkpoint file.
            strict: Enforce exact key matching when loading model state dicts.
            key_map: Optional mapping to rename state-dict keys before loading.
            trusted: ``False`` (default) loads safely — tensors and plain containers
                only, so the file cannot run code. A file holding other types is
                then refused; allow your own with
                :func:`torch.serialization.add_safe_globals`, or pass ``True`` for a
                file you trust (unpickling can execute arbitrary code).
        """
        self._load_checkpoint(
            Path(path), "💾 Loading checkpoint", strict=strict, key_map=key_map, trusted=trusted,
        )

    @final
    @_require_setup
    def load_weights(
        self,
        path: Path | str,
        *,
        strict: bool = False,
        key_map: dict[str, str] | None = None,
        trusted: bool = False,
    ) -> None:
        """
        Load only model weights from a checkpoint.

        A file that cannot be read loads nothing, as for :meth:`load_checkpoint` —
        one in another checkpoint format version included.

        Args:
            path: Path to the checkpoint file.
            strict: Enforce exact key matching.
            key_map: Optional mapping to rename state-dict keys before loading.
            trusted: As for :meth:`load_checkpoint` — ``False`` (default) loads
                safely; ``True`` unpickles whatever the file holds.
        """
        self._load_checkpoint(
            Path(path), "💾 Loading model weights",
            strict=strict, key_map=key_map, full=False, trusted=trusted,
        )

    @final
    @_require_setup
    def load_latest_checkpoint(self) -> None:
        """Load the most recently saved checkpoint."""
        self._load_checkpoint(self.get_latest_checkpoint_path(), "💾 Loading latest checkpoint")

    @final
    @_require_setup
    def load_best_checkpoint(self) -> None:
        """Load the full checkpoint from the best validation epoch.

        Restores everything — weights, optimizer, training state, and the metric
        history *as of the best epoch* — so the trainer rewinds to that epoch.
        To evaluate the best model without disturbing the current run, load only
        its weights with :meth:`load_best_weights` (what ``test(use_best=True)``
        does).
        """
        self._load_checkpoint(self.get_best_checkpoint_path(), "🏆 Loading best checkpoint")

    @final
    @_require_setup
    def load_best_weights(self) -> None:
        """Load only the model weights from the best checkpoint.

        Leaves the optimizer, training state, and recorded metrics untouched —
        the right tool for evaluating the best model mid-run without rewinding,
        unlike the full :meth:`load_best_checkpoint`.
        """
        self._load_checkpoint(
            self.get_best_checkpoint_path(), "🏆 Loading best weights", full=False,
        )

    @final
    def exclude_from_checkpoint(self, names: str | list[str]) -> None:
        """
        Exclude model(s) from future checkpoints.

        Args:
            names: Registered model name(s) to exclude.

        Raises:
            ValueError: If any name is not a registered model.
        """
        if isinstance(names, str):
            names = [names]
        invalid = [n for n in names if n not in self._models]
        if invalid:
            raise ValueError(f"Unregistered model(s) cannot be excluded: {invalid}")
        self._ckpt_excludes.update(names)

    @final
    def update_checkpoint_extras(self, extras: dict[str, Any]) -> None:
        """
        Add or overwrite entries in the checkpoint ``extras`` dict.

        Keep the values to tensors and plain containers (numbers, strings, lists,
        dicts): checkpoints are loaded safely, and a file holding any other type is
        refused — which, with ``resume=True``, stops the next run.

        Args:
            extras: Key-value pairs to merge into the extras dict.
        """
        self._ckpt_extras.update(extras)

    @final
    def get_checkpoint_extras(self) -> dict[str, Any]:
        """Return a copy of the checkpoint ``extras`` dict.

        Mirrors :meth:`update_checkpoint_extras`. After any checkpoint is loaded
        (full or weights-only), this reflects the restored extras, so it is the
        symmetric way to read back static metadata without overriding
        :meth:`on_load_checkpoint`.
        """
        return dict(self._ckpt_extras)

    @final
    def has_latest_checkpoint(self) -> bool:
        """Return ``True`` if ``latest.pth`` exists."""
        return self.get_latest_checkpoint_path().exists()

    @final
    def has_best_checkpoint(self) -> bool:
        """Return ``True`` if ``best.pth`` exists."""
        return self.get_best_checkpoint_path().exists()

    @final
    def get_latest_checkpoint_path(self) -> Path:
        """Return the path to the latest checkpoint."""
        return self.get_checkpoint_path(self.LATEST_CHECKPOINT_STEM)

    @final
    def get_best_checkpoint_path(self) -> Path:
        """Return the path to the best checkpoint."""
        return self.get_checkpoint_path(self.BEST_CHECKPOINT_STEM)

    @final
    def get_checkpoint_path(self, name: str) -> Path:
        """Return the path to ``{name}.pth`` in the checkpoints directory."""
        return self._checkpoints_dir / f"{name}.pth"

    # ── Config ────────────────────────────────────────────────────────────────

    @final
    @classmethod
    def from_config(cls, path: Path | str, **overrides: Any) -> Self:
        """
        Construct a trainer from a saved ``config.json`` — the inverse of
        :meth:`save_config`.

        The config records exactly the constructor arguments the original run
        customized (defaults omitted; see ``__init__``), so reconstruction is
        just ``cls(**config)``. Only ``BaseTrainer`` constructor arguments are
        consumed — filtered against the same signature that wrote them, so custom
        metadata added via :meth:`update_config` is ignored and a stale key from
        an older version is dropped rather than fatal. A subclass's own
        constructor arguments are not recorded in the base config and so must be
        supplied through *overrides*.

        Keyword *overrides* take precedence over the file: pass ``device`` to
        reload on a host without the original one, ``run_dir`` to write into a
        fresh directory, or any subclass argument the config omits.

        Args:
            path: The ``config.json`` file, or the run directory containing it.
            **overrides: Constructor arguments that replace the file's values.

        Returns:
            A new trainer instance.
        """
        path = Path(path)
        if path.is_dir():
            path = path / cls.CONFIG_FILENAME
        with path.open(encoding="utf-8") as f:
            config = json.load(f)
        params = cls._init_params()
        config = {key: value for key, value in config.items() if key in params}
        return cls(**{**config, **overrides})

    @final
    def update_config(self, entries: dict[str, Any]) -> None:
        """
        Add or overwrite entries in the trainer configuration.

        Args:
            entries: Key-value pairs to merge into the config.
        """
        self._config.update(entries)

    @final
    def save_config(self) -> None:
        """Serialize the trainer configuration to ``config.json`` in ``run_dir``."""
        write_json(self.get_config_path(), self._config, label="config", print_fn=self._warn)

    @final
    def get_config_path(self) -> Path:
        """Return the path to the config JSON file in ``run_dir``."""
        return self.run_dir / self.CONFIG_FILENAME

    # ── Metrics ───────────────────────────────────────────────────────────────

    @final
    def get_epoch_metrics(
        self,
        *,
        metric_names: list[str] | None = None,
        phase_names: list[str] | None = None,
    ) -> MetricTable:
        """
        Return epoch-level metrics, optionally filtered.

        Args:
            metric_names: Metrics to include. ``None`` returns all.
            phase_names: Phase names to include. ``None`` returns all.

        Returns:
            Filtered metric table.
        """
        return self._metrics.epoch_table(metric_names=metric_names, phase_names=phase_names)

    @final
    def get_step_metrics(
        self,
        *,
        metric_names: list[str] | None = None,
        phase_names: list[str] | None = None,
    ) -> MetricTable:
        """
        Return step-level metrics, optionally filtered.

        Args:
            metric_names: Metrics to include. ``None`` returns all.
            phase_names: Phase names to include. ``None`` returns all.

        Returns:
            Filtered metric table.
        """
        return self._metrics.step_table(metric_names=metric_names, phase_names=phase_names)

    @final
    def clear_metrics(self) -> None:
        """Clear all recorded epoch and step metrics."""
        self._metrics.clear()
        # The bindings only describe what those tables hold, so they go with them.
        self._phase_bindings.clear()

    @final
    def save_epoch_metric_plots(
        self,
        *,
        metric_names: list[str] | None = None,
        phase_names: list[str] | None = None,
    ) -> None:
        """
        Save epoch-level metric curve plots.

        Args:
            metric_names: Metrics to plot. ``None`` plots all.
            phase_names: Phase names to include. ``None`` includes all.
        """
        self._metrics.save_epoch_plots(
            self._get_metric_plot_path, metric_names=metric_names, phase_names=phase_names,
        )
        self.print("📈 Epoch-level metric curves saved.")

    @final
    def save_step_metric_plots(
        self,
        *,
        metric_names: list[str] | None = None,
        phase_names: list[str] | None = None,
    ) -> None:
        """
        Save step-level metric curve plots.

        Args:
            metric_names: Metrics to plot. ``None`` plots all.
            phase_names: Phase names to include. ``None`` includes all.
        """
        # The plot's own name carries the same "step" the file's does.
        self._metrics.save_step_plots(
            partial(self._get_metric_plot_path, prefix="step"),
            metric_names=metric_names, phase_names=phase_names,
        )
        self.print("📈 Step-level metric curves saved.")

    @final
    def export_epoch_metrics(
        self,
        *,
        metric_names: list[str] | None = None,
        phase_names: list[str] | None = None,
    ) -> Path:
        """
        Export epoch-level metrics to a JSON file.

        Args:
            metric_names: Metrics to export. ``None`` exports all.
            phase_names: Phase names to include. ``None`` includes all.

        Returns:
            Path to the written JSON file.
        """
        path = self._metrics.export_epoch(
            self._get_epoch_metrics_path(),
            metric_names=metric_names, phase_names=phase_names, print_fn=self._warn,
        )
        self.print(f"📄 Epoch-level metrics exported: {path.name}")
        return path

    @final
    def export_step_metrics(
        self,
        *,
        metric_names: list[str] | None = None,
        phase_names: list[str] | None = None,
    ) -> Path:
        """
        Export step-level metrics to a JSON file.

        Args:
            metric_names: Metrics to export. ``None`` exports all.
            phase_names: Phase names to include. ``None`` includes all.

        Returns:
            Path to the written JSON file.
        """
        path = self._metrics.export_step(
            self._get_step_metrics_path(),
            metric_names=metric_names, phase_names=phase_names, print_fn=self._warn,
        )
        self.print(f"📄 Step-level metrics exported: {path.name}")
        return path

    def _get_epoch_metrics_path(self) -> Path:
        """Return the path to the epoch metrics JSON file."""
        return self._get_metrics_path(self.EPOCH_METRICS_STEM)

    def _get_step_metrics_path(self) -> Path:
        """Return the path to the step metrics JSON file."""
        return self._get_metrics_path(self.STEP_METRICS_STEM)

    def _get_metrics_path(self, name: str) -> Path:
        """Return the path to ``{name}.json`` in the metrics directory."""
        return self._metrics_dir / f"{name}.json"

    def _get_metric_plot_path(
        self,
        metric_name: str,
        phase_name: str | None = None,
        prefix: str | None = None,
    ) -> Path:
        """Return the output path for a metric curve plot PNG."""
        filename = get_metric_plot_filename(metric_name, phase_name=phase_name, prefix=prefix)
        return self._plots_dir / filename

    # ── Logging & Display ─────────────────────────────────────────────────────

    @final
    def get_env_summary(self) -> dict[str, Any]:
        """Return the system and runtime environment summary as a dict.

        The host's own summary for this run's machine, followed by whatever
        :meth:`update_env_summary` added.
        """
        return env_summary(
            self.run_dir,
            gpu_index=self._cuda_index if torch.cuda.is_available() else None,
        ) | self._env_extras

    @final
    def update_env_summary(self, entries: dict[str, Any]) -> None:
        """
        Add or overwrite entries in the environment summary.

        What a framework can report on its own ends at the PyTorch stack; which
        further libraries — or dataset revisions, or commits — a result depends on
        is the project's own to declare::

            trainer.update_env_summary(package_versions("timm", "transformers"))
            trainer.update_env_summary({"commit": git_sha()})

        Declared entries close the summary, in insertion order, and reach both the
        printed banner and the dashboard's Environment panel. Call this before
        :meth:`train`: the banner is printed at the start of the run, ahead of
        ``setup()``.

        Args:
            entries: Key-value pairs to merge into the summary. A key that
                collides with a computed row replaces it.
        """
        self._env_extras.update(entries)

    def _print_env_summary(self) -> None:
        """Print a system and runtime environment summary for experiment reproducibility."""
        self._report.env(self.get_env_summary())

    def _print_config(self) -> None:
        """Print the current trainer configuration."""
        self._report.config(self._config)

    @final
    def get_model_summary(self) -> dict[str, str]:
        """Return the name and parameter counts of all registered models as a dict."""
        return self._models.summary()

    def _print_model_summary(self) -> None:
        """Print the name and parameter counts of all registered models."""
        self._report.model(self.get_model_summary())

    def _print_optimization_summary(self) -> None:
        """Print the optimizer, scheduler, and gradient-accumulation settings."""
        self._report.optimization(
            self._optimization.optimizer,
            self._optimization.scheduler,
            scheduler_interval=self._optimization.scheduler_interval,
            accumulation_steps=self.accumulation_steps,
        )

    @final
    @staticmethod
    def get_schedule_summary(*phases: Phase) -> dict[str, str]:
        """
        Return the shape of one epoch as a dict: each phase name mapped to how it runs.

        The schedule is an argument to ``train()``, not trainer state, so it is
        not part of ``config.json`` — that file holds constructor arguments and
        must unpack straight back through :meth:`from_config`. This is the shape's
        own summary, alongside the model's and the optimizer's.

        Args:
            *phases: The phases of one epoch, in the order they run.
        """
        return schedule_summary(*phases)

    def _print_schedule_summary(self, *phases: Phase) -> None:
        """Print the shape of one epoch — the phases, in the order they run."""
        self._report.schedule(self.get_schedule_summary(*phases))

    def _print_status(self) -> None:
        """Print the current training state (epoch, best monitored value, and recent metrics)."""
        self._report.status(
            completed_epochs=self._current_epoch,
            monitor=f"{self.monitor_phase} {self.monitor}",
            best_value=self._best_value,
            best_epoch=self._best_epoch,
            epochs_no_improve=self._epochs_no_improve,
            latest=self._metrics.latest(),
        )

    @final
    def print_metrics(self, metrics: dict[str, float], phase_name: str) -> None:
        """
        Print a flat metrics table for a given phase.

        Args:
            metrics: Mapping of metric name to value.
            phase_name: Phase label shown in the header.
        """
        self._report.metrics(metrics, phase_name)

    @final
    def print_dict_tree(
        self,
        tree: dict[str, Any],
        *,
        header: str | None = None,
        max_depth: int | None = None,
    ) -> None:
        """
        Pretty-print a nested dictionary in a tree format.

        Args:
            tree: Dictionary to display.
            header: Title shown above the tree.
            max_depth: Maximum nesting depth to expand. ``None`` is unlimited.
        """
        self._report.tree(tree, header=header, max_depth=max_depth)

    @final
    def print(self, msg: str | None = None, *, level: LogLevel = "info", indent: int = 0) -> None:
        """Forward a message to the logger."""
        self.logger.log(msg, level=level, indent=indent)

    # ── Cache ─────────────────────────────────────────────────────────────────

    @final
    def set_cache(self, key: str, value: Any) -> None:
        """Store *value* under *key* for cross-method communication within a step."""
        self._cache[key] = value

    @final
    def get_cache(self, key: str, default: Any = None) -> Any:
        """Return the cached value for *key*, or *default* if absent."""
        return self._cache.get(key, default)

    @final
    def clear_cache(self) -> None:
        """Remove all entries from the step cache."""
        self._cache.clear()

    # ── Snapshot ──────────────────────────────────────────────────────────────

    @final
    def snapshot_run(self, *, exclude: list[str] | None = None) -> None:
        """
        Mirror ``run_dir`` into ``run_snapshot_dir``.

        ``train()`` calls this after every epoch's artifacts are written, so a
        configured ``run_snapshot_dir`` keeps an up-to-date copy of the run without
        any further wiring — which is the point of a cloud-backed mirror on a host
        that may vanish. Call it yourself for a snapshot at any other moment.

        Repeating it is cheap and safe, which is what lets the loop do it unattended:
        the copy takes only the files that changed, replaces each atomically, and
        prunes last — so an interrupted snapshot leaves the mirror whole rather than
        gone.

        What the mirror leaves behind belongs to the run, not to a call, so it is
        configured as ``run_snapshot_exclude`` — a bare call takes whatever the
        trainer is set to take, whether the caller is you or the epoch loop.
        Nothing is excluded by default: the checkpoints are exactly what a mirror
        exists to preserve.

        *exclude* overrides that policy for this call alone. ``None`` (the default)
        defers to it, and ``[]`` mirrors everything even when the policy excludes
        something.

        A no-op when ``run_snapshot_dir`` is ``None``.

        Args:
            exclude: Top-level entry names to omit from this snapshot. ``None``
                defers to ``run_snapshot_exclude``.
        """
        if self.run_snapshot_dir is None:
            return
        copy_dir(
            src=self.run_dir,
            dst=self.run_snapshot_dir,
            exclude=self.run_snapshot_exclude if exclude is None else exclude,
        )

    # ── GPU Utilities ─────────────────────────────────────────────────────────

    @final
    def print_gpu_temperature(self) -> None:
        """Print the current GPU temperature via ``nvidia-smi``; warn above
        :attr:`_GPU_TEMP_WARN_C`.

        The reading itself comes from the GPU probe in ``_utils``; what is left here
        is the reporting, which is the trainer's job.
        """
        if not torch.cuda.is_available():
            self.print("CUDA not available. Skipping GPU temperature check.", level="warning")
            return

        try:
            temp = gpu_temperature(self._cuda_index)
        except FileNotFoundError:
            self.print("'nvidia-smi' not found. Skipping GPU temperature check.", level="warning")
            return
        except subprocess.CalledProcessError as e:
            self.print(f"'nvidia-smi' command failed: {e}", level="warning")
            return
        except Exception as e:
            self.print(f"Failed to get GPU temperature: {e}", level="warning")
            return

        if temp is None:
            self.print("GPU temperature info unavailable or invalid.", level="warning")
            return
        self.print(f"🌡️  GPU Temperature: {temp} °C")
        if temp > self._GPU_TEMP_WARN_C:
            self.print("GPU temperature is high! Consider cooling down.", level="warning")

    # ── Internal: Training Loop ───────────────────────────────────────────────

    def _execute_phase(self, phase: Phase, epoch: int | None = None) -> dict[str, float]:
        self._bind_phase_name(phase)
        self.clear_cache()
        with self._running(phase):
            self._set_training_mode(phase.training)
            self.on_phase_start(phase, epoch)
            metrics = self._iterate_phase(phase)
            self._record_epoch_metrics(metrics, phase.name)
            self._dash_update()
            self.on_phase_end(phase, epoch, metrics)
        # NOTE: no per-phase ``empty_cache()`` here — releasing cached blocks
        # back to the driver every phase forces the allocator to re-acquire
        # them next phase, which slows training. A single cleanup runs at the
        # end of ``train()``; call ``torch.cuda.empty_cache()`` yourself if needed.
        return metrics

    def _iterate_phase(self, phase: Phase) -> dict[str, float]:
        # Start each training phase with a clean gradient state so any
        # unstepped accumulation from the previous one (possible for
        # IterableDataset loaders whose length is unknown) is discarded —
        # including the per-cycle weight that would normalize those gradients.
        if phase.training:
            self._optimization.discard_gradients()
        pbar: tqdm | None = (
            tqdm(phase.loader, desc=f"{phase.name.capitalize()} Epoch", leave=self._KEEP_PROGRESS_BAR)
            if self.progress_bar else None
        )
        accumulated: dict[str, float] = {}
        total_weight = 0.0
        num_steps = self._loader_len(phase.loader)  # 0 for length-less IterableDataset loaders
        for step, batch in enumerate(pbar or phase.loader, 1):
            weight = float(self.get_batch_weight(batch))
            metrics = self._execute_step(batch, phase, step=step, num_steps=num_steps, weight=weight)
            self._metrics.accumulate(accumulated, metrics, weight)
            total_weight += weight
            if pbar is not None:
                self._update_pbar(pbar, metrics)

        return self._metrics.average(accumulated, total_weight)

    def _execute_step(
        self,
        batch: Any,
        phase: Phase,
        step: int | None = None,
        num_steps: int = 0,
        weight: float | None = None,
    ) -> dict[str, float]:
        # Marked here as well as in ``_execute_phase``: a step is a pass too, and
        # ``execute_step`` is a documented entry point of its own.
        with self._running(phase):
            batch = self._to_device(batch)
            self.on_step_start(phase, step, batch)
            # A training step fires the optimizer update only on the step that closes
            # an accumulation cycle (every step when accumulation_steps == 1).
            apply_update = phase.training and self._optimization.closes_cycle(step or 0, num_steps)
            # The per-batch weight drives gradient-accumulation normalization. The
            # epoch loop already computes it (for metric averaging) and passes it in;
            # the standalone ``execute_step`` path computes it here on demand.
            if phase.training and weight is None:
                weight = float(self.get_batch_weight(batch))
            metrics = self._compute_step(batch, phase, weight=weight, apply_update=apply_update)
            # Throttle intermediate steps, but always write the final step of a phase,
            # so the dashboard's epoch bar reaches the phase's end before the phase resets.
            self._dash_update(
                step=step or 0, num_steps=num_steps, step_metrics=metrics, phase=phase,
                throttle=num_steps <= 0 or step != num_steps,
            )
            if self.record_step_metrics and phase._records_steps:
                self._record_step_metrics(metrics, phase.name)
            self.on_step_end(phase, step, batch, metrics)
        return metrics

    def _compute_step(
        self,
        batch: Any,
        phase: Phase,
        *,
        weight: float | None,
        apply_update: bool = True,
    ) -> dict[str, float]:
        # ``weight`` has no default but may be ``None``: evaluation ignores it,
        # while training always supplies it (computed in ``_execute_step``).
        with torch.set_grad_enabled(phase.training):
            with self._optimization.autocast():
                loss = self.compute_loss(batch)
            # Validate *before* the optimizer touches the parameters. A non-finite
            # loss makes every gradient non-finite, and a single step on those
            # writes NaN into every weight — so the guard has to precede the step
            # or it reports the divergence over a model it has already destroyed.
            # Stopping here leaves the model intact and the run resumable from its
            # last checkpoint. (Reading the value syncs with the device; the step
            # pays that cost regardless, since ``loss`` is recorded as a metric.)
            loss_value = self._validated_loss(loss)
            # Backward and the optimizer update run outside autocast — as AMP
            # requires — while still under the grad-enabled context above.
            if phase.training:
                assert weight is not None  # guaranteed by _execute_step when training
                self._optimization.backward(loss, weight)
                # Fires on every backward, including mid-cycle accumulation steps.
                # Under fp16 AMP the gradients are still scaled here; see
                # ``on_before_optimizer_step`` for the unscaled, post-clip view.
                self.on_after_backward()
                # Normalize / clip / step only when the accumulation cycle is
                # complete. The norm is read after the hook above, so a norm that
                # hook sets is the one this update is clipped to.
                if apply_update:
                    self._optimization.update(
                        max_grad_norm=self.max_grad_norm,
                        before_step=self.on_before_optimizer_step,
                    )
        # The phase brings its own metric function, falling back to the trainer's
        # shared one — so no phase is privileged by name.
        metric_fn = phase.metric_fn or self.compute_metrics
        # Metrics never need gradients. Computing them under no_grad avoids
        # building and immediately discarding a graph on every step, which
        # otherwise leaks both memory and time during training phases (where
        # grad would still be enabled by the context above).
        with torch.no_grad(), self._optimization.autocast():
            # Plain floats from here on, so what a step returns, prints, and averages
            # is the same kind of number the tables record (see ``_plain_floats``).
            metrics = self._plain_floats(metric_fn(batch))
        # Loss leads, and it is the trainer's — a metric function can neither redefine
        # it nor displace it. Insertion order is what everything downstream reads the
        # metrics in (the console tables, the progress bar, the exports, the plots), and
        # the dashboard already puts loss first among its charts, so leading with it here
        # is what makes them agree rather than merely tend to.
        metrics.pop("loss", None)
        return {"loss": loss_value, **metrics}

    # ── Internal: Scheduler ───────────────────────────────────────────────────

    def _step_scheduler(self, monitor_value: float | None = None) -> None:
        # Checked here rather than left to the ``Optimization``: only the trainer
        # can say which metric of which phase was missing.
        if isinstance(self._optimization.scheduler, ReduceLROnPlateau) and monitor_value is None:
            raise ValueError(
                f"ReduceLROnPlateau requires the '{self.monitor}' metric from the "
                f"'{self.monitor_phase}' phase, but it was None this epoch. Give the "
                f"run a '{self.monitor_phase}' phase that reports '{self.monitor}' and "
                "runs every epoch (every=1), or use a different scheduler."
            )
        self._optimization.end_epoch(monitor_value)

    # ── Internal: Early Stopping / Mode ───────────────────────────────────────

    def _require_num_epochs(self) -> int:
        """Return ``num_epochs``, guarding everything reachable only from ``train()``
        against it being unset — the entry point itself, the epoch iterator, and the
        dashboard, which is live for exactly as long as a run is."""
        if self.num_epochs is None:
            raise ValueError(
                "train() requires num_epochs; pass it to the constructor "
                "(e.g. MyTrainer(num_epochs=10)). To only evaluate, use test() or "
                "execute_phase(); to inspect a saved file, use Checkpoint.load(...)."
            )
        return self.num_epochs

    @staticmethod
    def _validate_monitor_mode(monitor_mode: str) -> Literal["min", "max"]:
        # Typed as ``str``: the value also arrives unchecked, from a saved config.
        if monitor_mode not in ("min", "max"):
            raise ValueError(f"monitor_mode must be 'min' or 'max'; got {monitor_mode!r}")
        return cast(Literal["min", "max"], monitor_mode)

    def _validate_layout(self, dash_config: DashboardConfig) -> None:
        """Refuse an output layout that would put a run's files where they must not go.

        Every name the trainer writes under ``run_dir`` — the layout constants, and
        the dashboard's two files — must be a plain file or directory name, and no
        two that land in the same directory may be the same. Checked because the
        trainer deletes what these name: with ``METRICS_DIRNAME = ""`` the metrics
        directory *is* ``run_dir``, and a fresh run would clear all of it.
        """
        cls = type(self).__name__
        constants = {
            name: (f"{cls}.{name}", getattr(self, name))
            for name in (
                "CHECKPOINTS_DIRNAME", "METRICS_DIRNAME", "PLOTS_DIRNAME",
                "LOG_FILENAME", "CONFIG_FILENAME",
                "LATEST_CHECKPOINT_STEM", "BEST_CHECKPOINT_STEM",
                "EPOCH_METRICS_STEM", "STEP_METRICS_STEM",
            )
        }
        # Grouped by the directory the names land in — a name may repeat across
        # groups, never within one.
        groups = (
            [
                *(constants[name] for name in (
                    "CHECKPOINTS_DIRNAME", "METRICS_DIRNAME", "PLOTS_DIRNAME",
                    "LOG_FILENAME", "CONFIG_FILENAME",
                )),
                ("DashboardConfig.filename", dash_config.filename),
                ("DashboardConfig.data_filename", dash_config.data_filename),
            ],
            [constants["LATEST_CHECKPOINT_STEM"], constants["BEST_CHECKPOINT_STEM"]],
            [constants["EPOCH_METRICS_STEM"], constants["STEP_METRICS_STEM"]],
        )
        for group in groups:
            taken: dict[str, str] = {}
            for label, value in group:
                if not self._is_plain_name(value):
                    raise ValueError(
                        f"{label} must be a plain file or directory name: no path "
                        "separator or drive, none of < > : \" | ? *, no control "
                        "character, no whitespace at either end, no dot at the end, and "
                        f"not '', '.' or '..'; got {value!r}"
                    )
                # Compared the way the least particular filesystem compares: one
                # that ignores case reads 'Metrics' and 'metrics' as one entry, and
                # one that normalizes reads the two spellings of an accented
                # letter as one.
                key = unicodedata.normalize("NFC", value).casefold()
                other = taken.setdefault(key, label)
                if other != label:
                    raise ValueError(
                        f"{label} and {other} name the same entry ({value!r}); "
                        "they must differ"
                    )

    @staticmethod
    def _is_plain_name(value: object) -> bool:
        """Whether *value* names one entry of the directory it is joined to, and
        that entry only — on every platform, whichever one this is.

        The characters refused are the ones some filesystem reads as more than a
        name: a separator steps out of the directory, a colon names a drive (on
        Windows ``run_dir / "C:"`` is ``run_dir`` itself) or a stream, and Windows
        drops a trailing dot or space, so that ``"plots."`` is ``plots``.
        """
        return (
            isinstance(value, str)
            and value not in ("", ".", "..")
            and value == value.strip()
            and not value.endswith(".")
            and not any(c in '<>:"/\\|?*' or ord(c) < 32 for c in value)
        )

    def _worst_value(self) -> float:
        """The sentinel best-so-far value: any real metric beats it."""
        return float("-inf") if self.monitor_mode == "max" else float("inf")

    def _is_improvement(self, value: float, best: float) -> bool:
        return value > best if self.monitor_mode == "max" else value < best

    def _update_early_stopping(self, monitor_value: float | None) -> None:
        if monitor_value is None:
            return
        # A caller's own loop may hand over a NumPy scalar; it is saved as the best
        # value, so it is made a plain float for the same reason the metrics are.
        monitor_value = float(monitor_value)
        if self._is_improvement(monitor_value, self._best_value):
            self._best_value = monitor_value
            self._best_epoch = self._current_epoch
            self._epochs_no_improve = 0
        else:
            self._epochs_no_improve += 1
            n = self._epochs_no_improve
            self.print(f"No improvement for {n} {'epoch' if n == 1 else 'epochs'}.", level="warning")

    def _set_training_mode(self, training: bool) -> None:
        self._models.set_training_mode(training)
        self.on_set_training_mode(training)

    # ── Internal: Phases ──────────────────────────────────────────────────────

    @contextmanager
    def _running(self, phase: Phase) -> Generator[None]:
        """Mark *phase* as the one running, restoring the previous mark afterwards.

        What :attr:`current_phase` reads, and the reason it cannot go stale: the mark
        is scoped to the pass rather than assigned to it, so it unwinds on the way
        out — including when the pass raises — and nests without a phase having to
        know whether it is already marked.
        """
        previous = self._current_phase
        self._current_phase = phase
        try:
            yield
        finally:
            self._current_phase = previous

    def _bind_phase_name(self, phase: Phase) -> None:
        """Bind ``phase.name`` to *phase*, warning when the name meant another one.

        A phase name is a metric series — the tables, the plots, the exports, and
        ``monitor_phase`` are all keyed by it and nothing else. :meth:`_validate_phases`
        keeps one *schedule's* names apart, but nothing keeps successive *calls* apart,
        and two phases sharing a name concatenate into one series in silence. Every
        entry point runs its phase through here, so this is the one place a name can be
        caught changing hands.

        A warning rather than an error, in the same spirit as ``_validate_phases``:
        rebinding is exactly how a curriculum continues one series across successive
        loaders, and no rule can tell that from a collision. Only silence is wrong.
        """
        previous = self._phase_bindings.get(phase.name)
        if previous is not None and previous != phase:
            self.print(
                f"Phase {phase.name!r} already ran in this run as a different phase; its "
                "metrics append to the same series. Rename one of them if they measure "
                "different things.",
                level="warning",
            )
        self._phase_bindings[phase.name] = phase

    def _validate_phases(self, phases: tuple[Phase, ...]) -> None:
        """Reject a schedule that cannot mean what it says, and warn about the
        ones that can but almost certainly do not."""
        if not phases:
            raise ValueError(
                "train() requires at least one Phase, e.g. "
                "train(Phase('train', train_loader, training=True), Phase('val', val_loader))."
            )
        names = [p.name for p in phases]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(
                "Phase names must be unique — they key the metric tables, the plots, "
                f"and monitor_phase. Duplicated: {duplicates}"
            )
        if not any(p.training for p in phases):
            self.print(
                "No phase has training=True, so no gradient update will ever run. Pass "
                "training=True to the phase that should learn.",
                level="warning",
            )
        if self.patience is None:
            return
        monitored = next((p for p in phases if p.name == self.monitor_phase), None)
        if monitored is None:
            self.print(
                "Early stopping is enabled (patience set) but no phase is named "
                f"'{self.monitor_phase}' — it can never trigger without the "
                f"'{self.monitor}' metric from that phase. Rename the phase, or point "
                "monitor_phase at one in the schedule.",
                level="warning",
            )
        elif monitored.every > 1:
            self.print(
                f"The monitored phase '{self.monitor_phase}' runs only every "
                f"{monitored.every} epochs, so early stopping advances only on those "
                "epochs — patience counts them, not raw epochs.",
                level="warning",
            )

    def _phase_specs(self, phases: tuple[Phase, ...]) -> list[PhaseSpec]:
        """The schedule as the dashboard sees it — names, gradients, lengths, cadence."""
        return [
            PhaseSpec(
                name=p.name,
                training=p.training,
                steps=self._loader_len(p.loader),
                every=p.every,
            )
            for p in phases
        ]

    # ── Internal: Checkpoints (save) ──────────────────────────────────────────

    def _build_checkpoint(self, *, full: bool = True) -> Checkpoint:
        # ``Checkpoint`` owns the schema; a weights-only checkpoint is just
        # models + extras, so the training components are never even assembled.
        models = {
            k: v.state_dict()
            for k, v in self._models.items()
            if k not in self._ckpt_excludes
        }
        extras = dict(self._ckpt_extras)
        if not full:
            return Checkpoint.build(models=models, extras=extras, full=False)

        optimization = self._optimization
        checkpoint = Checkpoint.build(
            models=models,
            extras=extras,
            optimizer_state=optimization.optimizer.state_dict() if optimization.optimizer else None,
            scheduler_state=optimization.scheduler.state_dict() if optimization.scheduler else None,
            scaler_state=optimization.scaler.state_dict(),
            training_state={
                "current_epoch":     self._current_epoch,
                "best_value":        self._best_value,
                "best_epoch":        self._best_epoch,
                "epochs_no_improve": self._epochs_no_improve,
            },
            metrics={
                "epoch": self._metrics.epoch,
                "step":  self._metrics.step,
            },
        )
        # Subclasses attach custom state to full checkpoints only;
        # the weights-only path already returned.
        self.on_save_checkpoint(checkpoint)
        return checkpoint

    def _write_checkpoint(
        self,
        path: Path,
        checkpoint: Checkpoint,
        success_msg: str,
        source: Path | None = None,
    ) -> bool:
        """Write *checkpoint* to *path*, logging *success_msg* or a warning on failure.

        Given *source* — a file already holding this same checkpoint — the bytes
        are copied from it rather than serialized again. Parent directories are
        created either way. Returns ``True`` if the file was written.
        """
        try:
            if source is None:
                checkpoint.save(path)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                copy_file(source, path)
        except Exception as e:
            self.print(f"Failed to save {path.name}: {e}", level="warning")
            return False
        self.print(success_msg)
        return True

    # ── Internal: Checkpoints (load) ──────────────────────────────────────────

    def _load_checkpoint(
        self,
        path: Path | str,
        label: str,
        *,
        strict: bool = False,
        key_map: dict[str, str] | None = None,
        full: bool = True,
        trusted: bool = False,
        required: bool = False,
    ) -> None:
        """Load the checkpoint at *path* into the trainer.

        ``full=False`` takes the weights and extras alone. ``trusted`` is the
        caller's word that the file may be unpickled freely; every load the trainer
        starts on its own (resume, latest, best) leaves it ``False``. A file that
        cannot be read is a warning — unless ``required``, when it is an error.
        """
        self.print(f"{label} ...")
        self._report.rule()
        ckpt = self._read_checkpoint(path, trusted=trusted, required=required)
        if not ckpt:
            return

        loaded: dict[str, str] = {}

        for name, state_dict in ckpt.models.items():
            status = self._load_model_state_dict(
                model=self._models.get(name),
                name=name,
                state_dict=state_dict,
                strict=strict,
                key_map=key_map,
            )
            if status is not None:
                loaded[name] = status

        # Extras ride along with both full and weights-only checkpoints (see
        # ``_build_checkpoint``), so they round-trip on either load.
        if ckpt.extras:
            self._ckpt_extras.update(ckpt.extras)
            loaded["extras"] = "restored"

        if full:
            # Optimizer, scheduler, and scaler share one load-and-record path.
            for name, obj, state in (
                ("optimizer", self._optimization.optimizer, ckpt.optimizer_state),
                ("scheduler", self._optimization.scheduler, ckpt.scheduler_state),
                ("scaler",    self._optimization.scaler,    ckpt.scaler_state),
            ):
                status = self._load_state_dict(obj, name, state)
                if status is not None:
                    loaded[name] = status

            ts = ckpt.training_state
            self._current_epoch     = ts.get("current_epoch",     self._current_epoch)
            self._best_value        = ts.get("best_value",        self._best_value)
            self._best_epoch        = ts.get("best_epoch",        self._best_epoch)
            self._epochs_no_improve = ts.get("epochs_no_improve", self._epochs_no_improve)
            loaded["training_state"] = "restored"

            self._metrics.epoch = ckpt.metrics.get("epoch", self._metrics.epoch)
            self._metrics.step  = ckpt.metrics.get("step",  self._metrics.step)
            loaded["metrics"] = "restored"

            # Let subclasses restore any custom state from the loaded
            # checkpoint (the counterpart of ``on_save_checkpoint``).
            self.on_load_checkpoint(ckpt)

        self._report.tree(loaded, max_depth=0)

    def _read_checkpoint(
        self, path: Path | str, *, trusted: bool = False, required: bool = False,
    ) -> Checkpoint | None:
        """Read the checkpoint at *path*, or return ``None`` (logging a warning) on failure.

        A file in another format version than :attr:`Checkpoint.VERSION` is a
        failure like any other. With ``required``, a failure is raised instead: the
        caller cannot go on without the file.
        """
        try:
            ckpt = Checkpoint.load(path, map_location=self.device, trusted=trusted)
            if ckpt.version != Checkpoint.VERSION:
                # Refused whole rather than loaded in part: another format's keys are
                # not this one's, so what happened to match would go in and the rest
                # — optimizer, scheduler, metrics — would silently stay behind.
                found = "no format version" if ckpt.version is None else f"format version {ckpt.version!r}"
                raise ValueError(
                    f"the file carries {found}, and this train4all loads version "
                    f"{Checkpoint.VERSION!r} only. Checkpoint.load() still opens it, to "
                    "inspect it or to take its weights from .models by hand."
                )
            return ckpt
        except Exception as e:
            if isinstance(e, FileNotFoundError):
                problem = f"Checkpoint not found: {path}"
            else:
                problem = f"Failed to load checkpoint '{path}': {e}"
            # The safe loader names a type it refuses as a "global". Bytes that are
            # no checkpoint at all raise the same class without one, and get no
            # advice about types.
            refused_type = (
                not trusted and isinstance(e, pickle.UnpicklingError) and "global" in str(e).lower()
            )
            allow = "allow its types with torch.serialization.add_safe_globals([...])"
            if required:
                advice = f"If the file is yours, {allow} before training. " if refused_type else ""
                raise RuntimeError(
                    f"{problem}\nresume=True needs this checkpoint. {advice}"
                    "resume=False starts over instead, and deletes the run's existing checkpoints."
                ) from e
            if refused_type:
                problem += (
                    "\nThe file was read safely (tensors and plain containers only). "
                    f"If you trust it, {allow}, or load it with load_checkpoint(path, trusted=True)."
                )
            self.print(problem, level="warning")
        self.print()
        return None

    def _load_model_state_dict(
        self,
        model: nn.Module | None,
        name: str,
        state_dict: dict[str, Any] | None,
        strict: bool = False,
        key_map: dict[str, str] | None = None,
    ) -> str | None:
        if state_dict is None:
            return None
        if model is None:
            self.print(f"{name}: not registered — skipped", level="warning", indent=2)
            return None
        if key_map:
            # ``replace_dict_keys`` rebuilds any shape, so it can only promise
            # ``object``; a state dict in is a state dict out.
            state_dict = cast(dict[str, Any], replace_dict_keys(state_dict, key_map))
        try:
            missing, unexpected = model.load_state_dict(state_dict, strict=strict)
            parts = ["weights loaded"]
            if not strict:
                if missing:
                    parts.append(f"missing: {missing}")
                if unexpected:
                    parts.append(f"unexpected: {unexpected}")
            return ", ".join(parts)
        except Exception as e:
            self.print(f"{name}: failed to load ({e})", level="warning", indent=2)
            return f"failed ({e})"

    def _load_state_dict(
        self,
        obj: Optimizer | Scheduler | torch.amp.GradScaler | None,
        name: str,
        state_dict: dict[str, Any] | None,
    ) -> str | None:
        if obj is None or state_dict is None:
            return None
        try:
            obj.load_state_dict(state_dict)
            return "state loaded"
        except Exception as e:
            self.print(f"{name}: failed to load ({e})", level="warning", indent=2)
            return f"failed ({e})"

    # ── Internal: Metrics ─────────────────────────────────────────────────────

    def _record_epoch_metrics(self, metrics: dict[str, float], phase_name: str) -> None:
        self._metrics.record_epoch(self._plain_floats(metrics), phase_name)

    def _record_step_metrics(self, metrics: dict[str, float], phase_name: str) -> None:
        # ``step_metric_names`` is this trainer's setting, so it is applied before
        # the store is told anything — the store records what it is handed.
        if self.step_metric_names is not None:
            metrics = {k: v for k, v in metrics.items() if k in self.step_metric_names}
        self._metrics.record_step(self._plain_floats(metrics), phase_name)

    @staticmethod
    def _plain_floats(metrics: dict[str, Any]) -> dict[str, float]:
        """*metrics* with every value a built-in ``float``.

        What the metric tables hold is what a checkpoint saves, and the safe loader
        reads back tensors and plain numbers only — a NumPy scalar in a table would
        make the trainer's own checkpoint unreadable to it. So the tables take
        nothing else, whatever a metric function or a batch weight returned.
        """
        return {name: float(value) for name, value in metrics.items()}

    # ── Internal: Display ─────────────────────────────────────────────────────

    @contextmanager
    def _announcing_failure(self, started: datetime, num_epochs: int) -> Iterator[None]:
        """Run a start-of-run or end-of-run hook as part of the run it belongs to.

        ``on_run_start`` and ``on_run_end`` sit outside the loop, and so
        outside the handler that guards it — but the run has begun by the first
        and is not over until the second returns. If either raises, the run ended
        in a failure: the dashboard and the caller's ``notify`` are told so before
        the error goes on its way, rather than the page going quiet and nothing
        being sent. ``on_exception`` is not called: it is documented for the loop.
        """
        try:
            yield
        except BaseException as exc:
            self._dash_finalize(exc)
            self._notify(started, num_epochs, error=exc)
            raise

    def _run_elapsed(self) -> timedelta:
        """How long the run :meth:`train` started has been going, on the monotonic clock."""
        return timedelta(seconds=time.monotonic() - self._run_started_mono)

    def _notify(self, started: datetime, num_epochs: int, error: BaseException | None = None) -> None:
        """Hand the caller's ``notify`` a :class:`Notice` of how the run ended.

        Delivery is the caller's function and so is its failure: an exception it
        raises is downgraded to a warning here, because this is called on the way
        out of a failing run as well as a finished one, and a notifier's exception
        must never replace the run's own. A Ctrl-C while it runs is not the
        notifier's but the user's, and is let through: on the way out of a
        failing run it carries that run's error as its context, so the traceback
        still shows both.
        """
        if self.notify is None:
            return
        try:
            notice = self._notice(started, num_epochs, error)
            self.notify(notice)
        except Exception as exc:
            self._warn(f"notify failed — {type(exc).__name__}: {exc}")
        else:
            # The console names the run's ending, not the mail's envelope: the
            # bracketed tag is for an inbox, where this message sits among others.
            self.print(f"📨 Notification sent — {notice.title.removeprefix('[train4all] ')}\n")

    def _notice(self, started: datetime, num_epochs: int, error: BaseException | None) -> Notice:
        """Write the run's ending for someone who was not there.

        The title has to work alone, in a list of mail subjects: which run, how it
        ended, and the best value or the error it ended on. The body answers, in
        the order they would be asked, the questions that would otherwise mean a
        walk to the machine: what happened; what the result is; when and where it
        ran; and where the files are — the checkpoint to use, or the log to read
        and the checkpoint to resume from.
        """
        now = datetime.now()
        took = str(self._run_elapsed()).split(".")[0]
        run, done = self.run_dir.name, self._current_epoch
        best = (
            f"best {self.monitor_phase} {self.monitor} {self._best_value:.4f} at epoch {self._best_epoch}"
            if self._best_epoch is not None else ""
        )
        at = f"at epoch {done} of {num_epochs}" if done else "before the first epoch"

        if error is not None and not isinstance(error, KeyboardInterrupt):
            kind = type(error).__name__
            title = f"{run} failed {at}: {kind}"
            lead = [f"Failed {at} after {took}.", "", f"{kind}: {error}".removesuffix(": ")]
            # Name the place in the caller's own code: the innermost frame of an
            # out-of-memory error is somewhere inside torch, which tells them nothing.
            frames = traceback.extract_tb(error.__traceback__)
            own = [f for f in frames if not {"site-packages", "dist-packages"} & set(Path(f.filename).parts)]
            if frames:
                last = (own or frames)[-1]
                lead.append(f"Raised in {last.name} ({Path(last.filename).name}, line {last.lineno}).")
        elif error is not None:
            title = f"{run} interrupted {at}"
            lead = [f"Interrupted {at} after {took}."]
        elif done < num_epochs:
            stalled = self._epochs_no_improve
            title = f"{run} stopped early {at}" + (f": {best}" if best else "")
            lead = [f"Stopped early {at} after {took}: no improvement for "
                    f"{stalled} epoch{'' if stalled == 1 else 's'} (patience {self.patience})."]
        else:
            title = f"{run} finished" + (f": {best}" if best else "")
            lead = [f"Finished {done} epoch{'' if done == 1 else 's'} in {took}."]

        # The result: the best value, then each phase's latest figures. "Latest"
        # rather than "epoch N": a phase that runs every few epochs was last
        # measured earlier than the others, and a run cut short mid-epoch has some
        # phases one epoch ahead of the rest.
        table = self._metrics.epoch
        result = [f"{best[0].upper()}{best[1:]}."] if best else []
        figures = []
        for phase in dict.fromkeys(p for phases in table.values() for p in phases):
            values = [
                f"{metric} {phases[phase][-1]:.4f}" for metric, phases in table.items()
                if phases.get(phase) and phases[phase][-1] is not None
            ]
            if values:
                figures.append(f"  {phase}: {', '.join(values)}")
        if figures:
            result += ["Latest results:", *figures]
        elif error is not None:
            result.append("No epoch finished.")

        when = [
            f"Started {started.strftime(TIMESTAMP_FORMAT)}, ended {now.strftime(TIMESTAMP_FORMAT)}.",
            f"On {socket.gethostname()}, {self.device}.",
        ]

        files = [f"Run directory: {self.run_dir.resolve()}"]
        if error is None and self.get_best_checkpoint_path().exists():
            files.append(f"Best checkpoint: {self.get_best_checkpoint_path().resolve()}")
        latest = self.get_latest_checkpoint_path()
        if error is not None and latest.exists():
            files.append(f"Latest checkpoint: {latest.resolve()} (run again to resume from it)")
        log = self.run_dir / self.LOG_FILENAME
        if error is not None and log.exists():
            files.append(f"Log: {log.resolve()}")
        if self._dashboard is not None:
            files.append(f"Dashboard: {self._dashboard.path}")

        body = "\n\n".join("\n".join(part) for part in (lead, result, when, files) if part)
        return Notice(title=f"[train4all] {title}", body=body)

    def _warn(self, msg: str) -> None:
        """A :data:`~train4all.Printer` that warns — what a collaborator is handed
        when it has something to report but no say in how loudly."""
        self.print(msg, level="warning")

    def _update_pbar(self, pbar: tqdm, metrics: dict[str, float]) -> None:
        display = {
            k: f"{v:.4f}"
            for k, v in metrics.items()
            if self.progress_bar_metrics and k in self.progress_bar_metrics
        }
        if self.device.type == "cuda":
            used, total, _ = self._gpu.memory_mib()
            display["GPU"] = f"{used}/{total}"
        pbar.set_postfix(display)

    def _create_default_logger(self) -> UnifiedLogger:
        return UnifiedLogger(
            f"trainer_{id(self)}",
            log_path=self.run_dir / self.LOG_FILENAME,
            verbose=True,
            debug=self.debug,
            # Append across a resume so the log is continuous; start a fresh log
            # for a fresh run (resume=False), matching the cleared artifacts.
            file_mode="a" if self.resume else "w",
        )

    # ── Internal: Dashboard ───────────────────────────────────────────────────

    def _dash_init(self, phases: tuple[Phase, ...]) -> None:
        if self._dashboard is None:
            return
        self._dashboard.initialize(
            self._config,
            env_summary=self.get_env_summary(),
            model_summary=self.get_model_summary(),
            phases=self._phase_specs(phases),
            monitor=self.monitor,
            monitor_phase=self.monitor_phase,
        )
        self.print(f"🌐 Dashboard: {self._dashboard.url}\n")

    def _dash_heartbeat(self) -> None:
        """Refresh the dashboard liveness timestamp (no-op without a dashboard)."""
        if self._dashboard is not None:
            self._dashboard.heartbeat()

    def _dash_update(
        self,
        *,
        step: int = 0,
        num_steps: int = 0,
        step_metrics: dict[str, float] | None = None,
        phase: Phase | None = None,
        throttle: bool = False,
    ) -> None:
        if self._dashboard is None or not self._dashboard.active:
            return
        # Monotonic: an interval measured on the wall clock stalls or fires early
        # whenever that clock is adjusted.
        now = time.monotonic()
        if throttle and now - self._last_dash_write < self._DASH_THROTTLE_S:
            # Skipped, not forgotten: a run that dies before the next write is shown
            # at this step, rather than wherever the last write happened to fall.
            self._dash_skipped = {
                "step": step, "num_steps": num_steps, "step_metrics": step_metrics, "phase": phase,
            }
            return
        self._last_dash_write = now
        self._dash_skipped = None
        self._dashboard.update(
            self._current_epoch,
            self._require_num_epochs(),
            self._metrics.epoch,
            self._best_value,
            self._best_epoch,
            epochs_no_improve=self._epochs_no_improve,
            is_gradient_phase=phase.training if phase else False,
            step=step,
            num_steps=num_steps,
            step_metrics=step_metrics,
            phase_name=phase.name if phase else "",
            # A single value when the param groups agree, otherwise the full list
            # (the dashboard renders it as a range).
            learning_rate=self._optimization.learning_rate(),
            gpu_mem=self._dash_gpu_mem(),
        )

    def _dash_gpu_mem(self) -> tuple[float, float] | None:
        """``(used_gb, total_gb)`` for the dashboard's memory meter, or ``None``
        when not on CUDA. The same probe the progress bar reads."""
        return self._gpu.memory_gb() if self.device.type == "cuda" else None

    def _dash_finalize(self, error: BaseException | None = None) -> None:
        """Close the dashboard on how the run ended — *error* is what ended it, if
        anything did, so that a failed run's page says "failed" and why rather than
        going quiet and being declared *Offline* half a minute later.

        On that path this runs while an exception is already on its way out, so a
        dashboard that cannot be written is a warning and nothing more.
        """
        if self._dashboard is None:
            return
        try:
            if error is not None and self._dash_skipped is not None:
                self._dash_update(**self._dash_skipped)
            self._dashboard.finalize(
                self._current_epoch,
                self._require_num_epochs(),
                self._metrics.epoch,
                self._best_value,
                self._best_epoch,
                epochs_no_improve=self._epochs_no_improve,
                error=error,
            )
        except Exception as exc:
            if error is None:
                raise
            self._warn(f"dashboard could not record the failure — {type(exc).__name__}: {exc}")
            return
        time.sleep(self._dashboard.poll_s + self._DASH_EXTRA_WAIT_S)

    # ── Internal: Data Utilities ──────────────────────────────────────────────

    @staticmethod
    def _loader_len(loader: DataLoader) -> int:
        """Return ``len(loader)`` for progress estimation, or ``0`` when unknown
        (e.g. an ``IterableDataset`` loader exposes no length)."""
        try:
            return len(loader)
        except TypeError:
            return 0

    def _to_device(self, x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return x.to(self.device, non_blocking=True)
        if isinstance(x, dict):
            return {k: self._to_device(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            moved = [self._to_device(v) for v in x]
            return type(x)(moved)
        return x

    @staticmethod
    def _batch_size(batch: Any) -> int:
        if isinstance(batch, torch.Tensor):
            return batch.size(0)
        if isinstance(batch, dict):
            return BaseTrainer._batch_size(next(iter(batch.values())))
        if isinstance(batch, (list, tuple)) and batch:
            return BaseTrainer._batch_size(batch[0])
        raise TypeError(f"Cannot infer batch size from {type(batch)}")

    @staticmethod
    def _validated_loss(loss: torch.Tensor) -> float:
        val = loss.item()
        if not math.isfinite(val):
            raise RuntimeError(f"Invalid loss value: {val}")
        return float(val)

    # ── Internal: Precision & Config ──────────────────────────────────────────

    def _init_tf32(self) -> None:
        """Configure TF32 and the cuDNN autotuner from the ``tf32`` setting.

        TF32 lives entirely in torch's global backend flags, so this resolves the
        setting into them and keeps nothing of its own. ``None`` auto-enables both
        only when no ``seed`` is set, trading exact reproducibility for speed. Must
        run *after* :meth:`_reset_seed`, whose deterministic / ``benchmark=False``
        flags this may relax.
        """
        tf32 = self.tf32
        # TF32 only applies to CUDA; elsewhere it's a no-op, and an explicit
        # request that can't be honoured is warned about and ignored.
        if self.device.type != "cuda":
            if tf32:
                self.print(
                    f"tf32={tf32!r} was requested but device is '{self.device.type}'; "
                    "ignored (TF32 only applies to CUDA).",
                    level="warning",
                )
            return

        # ``None`` follows the seed (speed when not reproducing); a bool forces it.
        enabled = (self.seed is None) if tf32 is None else bool(tf32)
        if enabled and self.seed is not None:
            self.print(
                "tf32 is enabled alongside a fixed seed; runs are only approximately "
                "reproducible, since TF32 rounds fp32 matmul inputs to a 10-bit mantissa.",
                level="warning",
            )
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled
        torch.set_float32_matmul_precision("high" if enabled else "highest")
        # The cuDNN autotuner is nondeterministic and assumes fixed input sizes,
        # so enable it only when not seeding (it also conflicts with the
        # deterministic flags _reset_seed applies for a fixed seed).
        if enabled and self.seed is None:
            torch.backends.cudnn.benchmark = True

    @staticmethod
    def _init_params() -> MappingProxyType[str, inspect.Parameter]:
        """The constructor's parameters — the schema of the saved config.

        The one place both sides of ``config.json`` consult: ``_customized_config``
        filters what it writes against these defaults, and :meth:`from_config`
        filters what it reads against these names.
        """
        return inspect.signature(BaseTrainer.__init__).parameters

    def _customized_config(self, provided: dict[str, Any]) -> dict[str, Any]:
        """Return only the entries whose value differs from the constructor's
        default, so a saved config records exactly what the caller customized
        (e.g. ``num_epochs`` is recorded when set, omitted when left ``None``).
        """
        params = self._init_params()
        return {
            key: value
            for key, value in provided.items()
            if params[key].default is inspect.Parameter.empty
            or value != params[key].default
        }

    # ── Internal: GPU ─────────────────────────────────────────────────────────

    @property
    def _cuda_index(self) -> int:
        """Index of the CUDA device the trainer reports on and probes."""
        return cuda_index(self.device)
