"""How a loss becomes an update, for train4all.

``Optimization`` is the half of a training step that touches the parameters: the
optimizer and its scheduler, mixed precision (the autocast dtype and fp16's loss
scaler), and gradient accumulation with the weighting that keeps it a true mean.
The order those happen in — scale, backward, normalize, unscale, clip, step, and
then the scheduler, when it advances per step — is what makes each of them correct,
so it lives in one place.

Two things it deliberately does not do. It does not build the optimizer: which
parameters, at which learning rate, is a question about the models and the trainer's
configuration, so the trainer builds one and hands it over. And it keeps no reference
to the trainer, so it fires no hook of its own: a step is two calls, :meth:`backward`
and :meth:`update`, with the trainer's ``on_after_backward`` between them, and the
clipping norm in force arrives with the second — after that hook has had its say.
"""

from collections.abc import Callable
from typing import Any, Literal, cast

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

__all__ = [
    "Optimization",
    "Scheduler",
    "SchedulerInterval",
    "validate_accumulation_steps",
    "validate_amp",
]

type Scheduler = LRScheduler | ReduceLROnPlateau
"""A learning-rate scheduler: one of the two unrelated classes torch gives them."""

type SchedulerInterval = Literal["epoch", "step"]
"""What a scheduler advances once per: an epoch, or an optimizer update."""


def validate_amp(amp: bool | str | None) -> bool | Literal["bf16", "fp16"] | None:
    """Return *amp* as one of the spellings the trainer stores, or raise ``ValueError``."""
    # Typed as ``str``: the value also arrives unchecked, from a saved config.
    # Any case is taken and the lowercase form kept, so what the trainer stores,
    # reports, and saves is always one of the two spellings the type names.
    if not isinstance(amp, str):
        return amp
    if amp.lower() not in ("bf16", "fp16"):
        raise ValueError(f"amp must be a bool, 'bf16', 'fp16', or None; got {amp!r}")
    return cast(Literal["bf16", "fp16"], amp.lower())


def validate_accumulation_steps(accumulation_steps: int) -> int:
    """Return *accumulation_steps*, or raise ``ValueError`` when it is below ``1``."""
    # Rejected rather than clamped to 1: silently rewriting the caller's value
    # would still record the *given* one in ``config.json``, so the saved run
    # would claim a setting it never trained with. ``Phase.every`` rejects the
    # same way.
    if accumulation_steps < 1:
        raise ValueError(
            f"accumulation_steps must be >= 1; got {accumulation_steps}"
        )
    return accumulation_steps


class Optimization:
    """
    The optimizer, the scheduler, mixed precision, and gradient accumulation.

    Args:
        device: The device the run trains on. Mixed precision applies on CUDA only.
        amp: The trainer's ``amp`` setting, as :func:`validate_amp` returns it.
        accumulation_steps: The trainer's ``accumulation_steps``, as
            :func:`validate_accumulation_steps` returns it.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        amp: bool | Literal["bf16", "fp16"] | None,
        accumulation_steps: int,
    ) -> None:
        self.device = device
        self.amp = amp
        self.accumulation_steps = accumulation_steps
        self.optimizer: Optimizer | None = None
        self.scheduler: Scheduler | None = None
        self.scheduler_interval: SchedulerInterval = "epoch"

        # Autocast dtype: an explicit "bf16"/"fp16" selects it; anything else (the
        # ``None``/bool forms) defaults to bf16.
        self.amp_dtype: torch.dtype = torch.float16 if amp == "fp16" else torch.bfloat16
        # Enabled unless explicitly disabled (``amp=False``), and only on CUDA.
        self.amp_enabled: bool = amp is not False and device.type == "cuda"
        # A GradScaler matters only for fp16: bf16's fp32-range exponent cannot
        # underflow gradients, so it needs no loss scaling. A disabled scaler is a
        # transparent passthrough, keeping the step uniform across precisions.
        self.scaler = torch.amp.GradScaler(
            enabled=self.amp_enabled and self.amp_dtype is torch.float16
        )

        # Running weight sum of the in-progress accumulation cycle; unused when
        # accumulation_steps == 1.
        self._cycle_weight: float = 0.0

    # ── Setting Up ────────────────────────────────────────────────────────────

    def set_scheduler(
        self,
        scheduler: Scheduler | Callable[..., Scheduler],
        *,
        interval: SchedulerInterval = "epoch",
        **kwargs: Any,
    ) -> None:
        """
        Hold *scheduler*, building it from its class around the optimizer if need be.

        Args:
            scheduler: A scheduler instance, or a class to build one from.
            interval: What the scheduler advances once per: ``"epoch"``, or
                ``"step"`` for every optimizer update.
            **kwargs: Further arguments for the class. Class form only.

        Raises:
            ValueError: *interval* is neither ``"epoch"`` nor ``"step"``, or it is
                ``"step"`` for a ``ReduceLROnPlateau``.
            TypeError: An instance was given alongside arguments that only build one.
            RuntimeError: A class was given before there is an optimizer to drive.
        """
        # Checked at run time too: the value also arrives from untyped callers.
        if interval not in ("epoch", "step"):
            raise ValueError(f"interval must be 'epoch' or 'step'; got {interval!r}")
        # The two classes are named again rather than asked through ``Scheduler``,
        # because naming them is what lets the type checker verify the pair: a third
        # kind added to the alias survives this test, and the call below then fails to
        # type-check as "not callable". Through the alias it would narrow nothing, and
        # the drift would reach a user as an instance mistaken for a class to build.
        if isinstance(scheduler, (LRScheduler, ReduceLROnPlateau)):
            if kwargs:
                raise TypeError(
                    "A ready-made scheduler already carries its arguments; further "
                    "arguments apply only when building one from its class, e.g. "
                    "set_scheduler(CosineAnnealingLR, T_max=self.num_epochs)."
                )
        elif self.optimizer is None:
            raise RuntimeError(
                "A scheduler built from its class needs the optimizer it drives; "
                "call set_optimizer() first."
            )
        else:
            scheduler = scheduler(self.optimizer, **kwargs)

        # After building, since only then is a class known for what it makes — and
        # before storing, so a refused scheduler leaves the previous one in place.
        if interval == "step" and isinstance(scheduler, ReduceLROnPlateau):
            raise ValueError(
                "ReduceLROnPlateau reads a metric that exists once per epoch, so it "
                "cannot advance per step; use interval='epoch'."
            )
        self.scheduler = scheduler
        self.scheduler_interval = interval

    def clear(self) -> None:
        """Forget the optimizer and the scheduler."""
        self.optimizer = None
        self.scheduler = None
        self.scheduler_interval = "epoch"

    def reset_scaler(self) -> None:
        """Re-initialize the AMP ``GradScaler``, preserving whether it is enabled.

        Its fp16 loss scale adapts during training; rebuilding discards that
        adaptation so a fresh run starts from the construction-time scale. (bf16
        and full precision keep a disabled, passthrough scaler.)
        """
        self.scaler = torch.amp.GradScaler(enabled=self.scaler.is_enabled())

    # ── Reading ───────────────────────────────────────────────────────────────

    def learning_rate(self) -> float | list[float] | None:
        """The optimizer's current learning rate, across its param groups.

        A single value when the groups agree, the full list when they differ, and
        ``None`` with no optimizer or no group that carries a rate.
        """
        if self.optimizer is None:
            return None
        rates = [group["lr"] for group in self.optimizer.param_groups if group.get("lr") is not None]
        if not rates:
            return None
        return rates[0] if len(set(rates)) == 1 else rates

    # ── Stepping ──────────────────────────────────────────────────────────────

    def autocast(self) -> torch.autocast:
        """Autocast context for the configured AMP device/dtype.

        A transparent no-op when AMP is disabled (``enabled=False``).
        """
        return torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled)

    def discard_gradients(self) -> None:
        """Drop any gradients left unstepped, and the cycle weight that would
        normalize them. A no-op without an optimizer."""
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            self._cycle_weight = 0.0

    def closes_cycle(self, step: int, num_steps: int) -> bool:
        """Whether the 1-based ``step`` ends a gradient-accumulation cycle and
        should trigger an optimizer update.

        Every ``accumulation_steps``-th step is a boundary, as is the final step
        of a known-length epoch (``num_steps``) — so a short tail cycle is flushed
        rather than dropped. Length-unknown loaders (``num_steps == 0``) cannot
        detect their last step, so their tail is discarded by the next epoch's
        opening :meth:`discard_gradients`.
        """
        return step % self.accumulation_steps == 0 or (num_steps > 0 and step == num_steps)

    def backward(self, loss: torch.Tensor, weight: float) -> None:
        """
        Backpropagate *loss* into the gradients the next :meth:`update` applies.

        Args:
            loss: The step's loss — the mean over its batch.
            weight: The batch's weight in the accumulated mean. Unused when
                ``accumulation_steps`` is ``1``.

        Raises:
            RuntimeError: There is no optimizer.
        """
        if self.optimizer is None:
            raise RuntimeError("An optimizer is required for training.")

        # Fast path: with no accumulation, one backward is one full update and
        # the loss is already the per-batch mean, so no weighting is needed.
        # A disabled scaler (bf16 / no AMP) is a transparent passthrough.
        if self.accumulation_steps == 1:
            self.scaler.scale(loss).backward()
            return

        # Gradient accumulation. Weight each micro-batch's loss by its sample/
        # token count so the accumulated gradient is the true weighted mean over
        # the whole effective batch — Σ wᵢ∇Lᵢ / Σ wᵢ. A plain loss/N is only
        # correct when every micro-batch carries the same number of items; with
        # variable-length sequences it over-weights the shorter batches.
        self._cycle_weight += weight
        self.scaler.scale(loss * weight).backward()

    def update(self, *, max_grad_norm: float | None, before_step: Callable[[], None]) -> None:
        """
        Normalize, clip, and apply the accumulated gradients: one optimizer step.

        Call it on the step that closes an accumulation cycle (see
        :meth:`closes_cycle`) — every step, when ``accumulation_steps`` is ``1``. A
        scheduler set to advance per step advances here, after the update.

        Args:
            max_grad_norm: Clip the global gradient norm to this before the update.
                ``None`` leaves the gradients unclipped.
            before_step: Called before the optimizer step, on gradients in their
                final form — normalized, unscaled if clipping, and clipped.

        Raises:
            RuntimeError: There is no optimizer.
        """
        if self.optimizer is None:
            raise RuntimeError("An optimizer is required for training.")
        optimizer = self.optimizer

        if self.accumulation_steps > 1:
            # Divide the accumulated gradient by the cycle's total weight to recover
            # the weighted mean. A short tail cycle (final, partial accumulation
            # window) divides by its own weight, not a full N, so it is unbiased too.
            # Multiplying by a constant commutes with the AMP loss-scale, so the
            # normalization is applied to the still-scaled gradients and ``unscale_``
            # is only needed when clipping (which must see real-unit gradients).
            grad_scale = 1.0 / self._cycle_weight if self._cycle_weight > 0 else 1.0
            self._cycle_weight = 0.0
            if grad_scale != 1.0:
                for group in optimizer.param_groups:
                    for p in group["params"]:
                        if p.grad is not None:
                            p.grad.mul_(grad_scale)
        if max_grad_norm is not None:
            # Gradients must be unscaled into real units before clipping;
            # unscale_ is a no-op on a disabled scaler.
            self.scaler.unscale_(optimizer)
            # Clip exactly the parameters the optimizer owns — the same set
            # unscale_ just rescaled and step() will update.
            params = [p for group in optimizer.param_groups for p in group["params"]]
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        before_step()
        # fp16's scaler skips the optimizer step when it finds a non-finite
        # gradient, and lowers its scale in the same ``update()`` — the one sign of
        # a skip it gives. (A disabled scaler steps always, and has no scale to read.)
        scale = self.scaler.get_scale() if self.scaler.is_enabled() else None
        self.scaler.step(optimizer)
        self.scaler.update()
        optimizer.zero_grad(set_to_none=True)
        stepped = scale is None or self.scaler.get_scale() >= scale
        # A per-step scheduler counts optimizer updates, so an update that did not
        # happen does not advance it.
        if stepped and self.scheduler is not None and self.scheduler_interval == "step":
            # Never a ReduceLROnPlateau: ``set_scheduler`` refuses that pairing.
            cast(LRScheduler, self.scheduler).step()

    def end_epoch(self, metric: float | None = None) -> None:
        """
        Advance a per-epoch scheduler, at the end of an epoch.

        A no-op without a scheduler, and for one that advances per step: that one
        moved with each optimizer update already.

        Args:
            metric: The value ``ReduceLROnPlateau`` watches. Other schedulers
                ignore it.

        Raises:
            ValueError: The scheduler is a ``ReduceLROnPlateau`` and *metric* is ``None``.
        """
        if self.scheduler is None or self.scheduler_interval == "step":
            return
        if isinstance(self.scheduler, ReduceLROnPlateau):
            if metric is None:
                raise ValueError("ReduceLROnPlateau needs the value it watches; got None.")
            self.scheduler.step(metric)
        else:
            self.scheduler.step()
