# The Trainer

## Abstract Methods

Subclass `BaseTrainer` and implement its three abstract methods:

```python
def setup(self) -> None:
    # Initialize and register models, optimizer, and scheduler.
    # Called once before training or evaluation begins.
    ...

def compute_loss(self, batch: Any) -> torch.Tensor:
    # Compute and return a scalar loss tensor.
    # The batch is already on the training device.
    ...

def compute_metrics(self, batch: Any) -> dict[str, float]:
    # Return a flat dict of metric name → scalar value.
    # Called immediately after compute_loss; the step cache is populated.
    # The default metric function for every phase that doesn't bring its own.
    ...
```

`compute_loss` and `compute_metrics` run for every phase, and neither is told which one. Where a training pass must differ — augmentation, teacher forcing, a heavier loss — branch on [`self.training`](#lifecycle-hooks).

### Optional: Test-Only Metrics

The final evaluation runs once, so it can afford heavier, report-only metrics that would be wasteful every epoch. `compute_test_metrics` is the metric function the `test(loader)` shorthand gives the phase it builds; the default delegates to `compute_metrics`, so test mirrors validation until you override it:

```python
def compute_test_metrics(self, batch: Any) -> dict[str, float]:
    metrics = self.compute_metrics(batch)        # reuse the shared metrics
    metrics["auc"] = roc_auc_score(...)          # plus report-only extras
    return metrics
```

Nothing routes here by phase *name*, and no entry point injects it — this is simply a default a [`Phase`](#phases) can be given, so any phase can carry it: `Phase("audit", audit_loader, metric_fn=self.compute_test_metrics)`.

---

## Phases

An epoch is a sequence of **phases**, and `train()` takes that sequence directly — the loop has no built-in notion of "train" and "val" beyond the names you choose. A `Phase` is the one place a pass over data is described, and every entry point that runs one speaks it: [`train()`](#training--evaluation), [`test()`](#training--evaluation), and the [`execute_phase()` / `execute_step()`](#custom-training-loop) building blocks.

| Field | Default | Description |
| :-- | :-- | :-- |
| `name` | — | Keys the metric tables, the plots, the dashboard legend, and `monitor_phase`. Unique within a run. |
| `loader` | — | The `DataLoader` iterated for this phase. |
| `training` | `False` | Run with gradients and step the optimizer. Most phases only measure, so evaluation is the default. |
| `metric_fn` | `None` | This phase's per-batch metric function. `None` uses the trainer's `compute_metrics`. Named for what it holds — a *function*, not the metric values `metrics` means everywhere else. |
| `every` | `1` | Run only on epochs divisible by this, so an expensive measurement need not be paid every epoch. |
| `record_steps` | `None` | Take part in `record_step_metrics`. `None` follows `training`. |

The **name** is load-bearing: a phase name *is* a metric series, and nothing else keys the tables, the plots, or the exports. `train()` rejects a schedule with duplicate names outright; across separate calls the trainer cannot tell a collision from a curriculum deliberately continuing one series on a new loader, so it warns instead — but it never lets a name change hands in silence.

A `Phase` is frozen, and a derived accessor answers a question its raw fields only imply. The type of a metric function is exported as `MetricFn`, for annotating your own:

```python
from train4all import MetricFn, Phase     # MetricFn = Callable[[Any], dict[str, float]]

phase.runs_at(epoch)     # bool  — whether the phase runs at this 1-based epoch
```

The canonical run is two phases:

```python
trainer.train(
    Phase("train", train_loader, training=True),
    Phase("val", val_loader),
)
```

Anything else is the same expression with more phases. To keep the training pass cheap, compute only the loss there and measure the expensive metrics periodically on a subset of the same data:

```python
trainer.train(
    Phase("train", train_loader, training=True, metric_fn=lambda _: {}),
    Phase("train_eval", train_subset_loader, every=5),
    Phase("val", val_loader),
)
```

`metric_fn=lambda _: {}` suppresses only the metric *function* — `loss` is always recorded — so the training pass reports loss alone while `train_eval` reports the full metric set on a slice of the training data, every fifth epoch. The three phases then plot as three curves, each in its own color, in every chart.

Best-checkpoint selection and early stopping read `monitor` from the phase named by `monitor_phase` (`"val"` by default), taking only the value produced **this** epoch — so a monitored phase that sits out an epoch (`every > 1`) yields no value rather than a stale one. Point `monitor_phase` at any phase you like:

```python
MyTrainer(num_epochs=40, patience=5, monitor="accuracy", monitor_mode="max", monitor_phase="val")
```

---

## Training & Evaluation

```python
trainer.train(
    Phase("train", train_loader, training=True),
    Phase("val", val_loader),
)
```

Run the full training loop. Calls `prepare_run()` first, then iterates epochs, running the given [phases](#phases) in order within each one, and handles early stopping, checkpointing, and dashboard updates automatically.

```python
metrics: dict[str, float] = trainer.test(test_loader, use_best=True)
```

Evaluate once, outside the training loop. When `use_best=True`, loads the best **weights** from `best.pth` before running — use this for final reporting after `train()` completes. Only the weights are loaded, so evaluation never rewinds the epoch counter or truncates the recorded metric history to the best epoch (call `load_best_checkpoint()` for that deliberate full rewind).

The final evaluation is one ordinary [phase](#phases), so `test()` speaks the same vocabulary `train()` does. A `DataLoader` is shorthand for the canonical test phase — these two lines are the same call:

```python
trainer.test(test_loader)
trainer.test(Phase("test", test_loader, metric_fn=trainer.compute_test_metrics))
```

Pass a `Phase` to say anything the shorthand cannot — above all a **name**, since the name is what the metrics, the plots, and the exports are filed under. Two test sets need two names, or their curves silently concatenate under one:

```python
trainer.test(Phase("test_id",  id_loader,  metric_fn=trainer.compute_test_metrics))
trainer.test(Phase("test_ood", ood_loader, metric_fn=trainer.compute_test_metrics))
```

A phase you pass means exactly what it means everywhere else — nothing is injected into it, so `metric_fn=None` is the trainer's `compute_metrics`, as always. [`compute_test_metrics`](#optional-test-only-metrics) is what the *shorthand* reaches for, not a rule `test()` applies.

---

## Setup Helpers

Intended for use inside your `setup()` implementation:

```python
# Register models and move them to the training device.
self.set_models({"encoder": enc, "head": head})    # multiple at once
self.set_model("backbone", backbone)                # one at a time

# Optionally compile a model in place for graph-level speedups (PyTorch 2.0+).
# The registered module is compiled, so your compute_loss runs the optimized
# graph and checkpoints keep their original keys.
self.set_model("decoder", decoder, compile=True)

# Set the optimizer. Given the class, the trainer supplies what it already knows:
# the trainable parameters, and `learning_rate` as `lr` (dropped when it is None,
# so learning-rate-free optimizers just work).
self.set_optimizer(torch.optim.AdamW)

# Restrict it to some models, or pass further hyperparameters — same call.
self.set_optimizer(torch.optim.AdamW, targets="head", weight_decay=0.01)

# An instance is stored untouched: the escape hatch for hand-built param groups.
self.set_optimizer(torch.optim.AdamW([
    {"params": self.encoder.parameters(), "lr": 1e-4},
    {"params": self.head.parameters(),    "lr": 1e-3},
]))

# Set a learning-rate scheduler (optional). The class form gets the registered
# optimizer, so `setup()` needs no local variable to hand it on.
self.set_scheduler(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=self.num_epochs)

# A schedule that moves with every optimizer update (OneCycleLR, warm-up) takes
# interval="step"; `total_steps` is the update count of the whole run.
self.set_scheduler(
    torch.optim.lr_scheduler.OneCycleLR, interval="step",
    max_lr=0.1, total_steps=self.total_steps,
)

# Collect all trainable parameters (deduplicated) from registered models.
params = self.get_trainable_params()

# Restrict to specific models, or exclude some.
params = self.get_trainable_params(targets="head", exclude_targets="encoder")
```

`set_scheduler` advances the scheduler once per epoch by default. With `interval="step"` it advances once per optimizer update instead, and not at the end of the epoch. An update is not a batch: under `accumulation_steps > 1` the scheduler moves once per cycle, including a short last cycle of a loader whose length is known. `ReduceLROnPlateau` reads a per-epoch metric, so `interval="step"` with it raises `ValueError`; so does any `interval` other than `"epoch"` and `"step"`, and a refused call leaves the registered scheduler as it was. The startup summary marks a per-step scheduler, e.g. `OneCycleLR (per step)`.

`total_steps` counts the optimizer updates of the whole run from the phases given to `train()`: for each `training=True` phase, `ceil(len(loader) / accumulation_steps)` times the epochs it runs in (`num_epochs // every`). A resumed run reports the same number, and early stopping does not shorten it. It is `None` when a training phase's loader has no length, and before `train()` has been called. `setup()` also runs for `test()`, `load_weights()` and a loop of your own, where no phases are known; if `setup()` has already run that way and read `total_steps` as `None`, `train()` warns that anything sized from it was built without it. Call `clear_setup()` before `train()` to build it again.

`set_optimizer` reads the parameters at the moment you call it, so [`freeze()`](#model-management) belongs above it. A `learning_rate` dict keyed by model name is expanded into one param group per model, which is the one case where `targets` and `exclude_targets` are refused — the keys already name the models.

> **`compile=True` on a Windows code page that is not UTF-8** raises `UnicodeDecodeError` on the first compile: PyTorch opens its codegen templates without naming an encoding, and a default of cp932 or cp1252 cannot decode them. The bug is PyTorch's, not train4all's, and `PYTHONUTF8=1` (or `python -X utf8`) sidesteps it. Nothing else here needs it — the console sets its own encoding on import.

---

## Model Management

```python
self.freeze("encoder")             # disable gradients
self.unfreeze("encoder")           # re-enable gradients
self.reset_parameters("head")      # re-initialize weights in place

# Targets accept a name string, an nn.Module instance, or a list of either.
self.freeze(["encoder", self.head])
```

---

## Lifecycle Hooks

Override any of these no-ops to inject logic at any stage of the loop:

```python
# Training run
def on_run_start(self) -> None: ...
def on_run_end(self) -> None: ...
def on_exception(self, exc: BaseException) -> None: ...                # loop aborted; re-raised afterwards

# Epoch — the whole epoch, once per epoch
def on_epoch_start(self, epoch: int) -> None: ...
def on_epoch_end(self, epoch: int) -> None: ...

# Phase — once per phase within the epoch
def on_phase_start(self, phase: Phase, epoch: int | None) -> None: ...
def on_phase_end(self, phase: Phase, epoch: int | None, metrics: dict[str, float]) -> None: ...

# Step
def on_step_start(self, phase: Phase, step: int | None, batch: Any) -> None: ...
def on_step_end(self, phase: Phase, step: int | None, batch: Any, metrics: dict[str, float]) -> None: ...

# Optimization
def on_set_training_mode(self, training: bool) -> None: ...
def on_after_backward(self) -> None: ...                              # before unscale/clip (fp16 grads still scaled)
def on_before_optimizer_step(self) -> None: ...                       # after unscale/clip, before optimizer.step()

# Checkpoint (full checkpoints only, not weights-only)
def on_save_checkpoint(self, checkpoint: Checkpoint) -> None: ...      # attach custom state (checkpoint.custom["ema"] = ...)
def on_load_checkpoint(self, checkpoint: Checkpoint) -> None: ...      # read it back after restore
```

The phase and step hooks receive the [`Phase`](#phases) itself, not just its name, so a hook can branch on what the pass actually *is* (`phase.training`, `phase.loader`) rather than on a string. The hooks that receive neither — and `compute_loss`, `compute_metrics`, `get_batch_weight`, which are handed only a batch — read the same fact from the trainer:

```python
self.current_phase    # the Phase currently running, or None between passes
self.training         # whether that pass computes gradients; False between passes
```

Both are read-only views of the running pass rather than a second copy of it: the `Phase` stays the only source of truth and the trainer records merely which one is live, so `self.training` inside `compute_loss` cannot disagree with the `phase.training` its hooks are handed. The mark is scoped to the pass and unwinds when it ends, exceptions included. Note that it describes the **pass**, not the loop — `self.training` is `False` in `on_epoch_end`, which runs between passes, while [`is_run_complete()`](#state-inspection) is the question about the run.

A few timing guarantees worth knowing:

- The step cache is cleared **before** `on_phase_start` fires.
- Epoch metrics for the completed phase are already recorded **before** `on_phase_end` fires, so `get_epoch_metrics()` reflects the current epoch inside that hook.
- `on_exception` fires for any error — including `KeyboardInterrupt` (Ctrl-C) — and the exception is **re-raised** afterwards. No checkpoint is auto-saved, since a mid-epoch save would persist an incomplete state.
- `on_save_checkpoint` / `on_load_checkpoint` fire only for **full** checkpoints; weights-only saves/loads stay pure (models + extras). They pair with `update_checkpoint_extras()` for round-tripping custom state across a resume. Keep that state to tensors and plain containers, so the file still [loads safely](checkpointing.md#loading-safely).

---

## Step Cache

`set_cache` and `get_cache` share tensors between `compute_loss` and `compute_metrics` within a single step, eliminating redundant forward passes:

```python
def compute_loss(self, batch):
    logits = self.model(batch["x"])
    self.set_cache("logits", logits.detach())    # store
    return F.cross_entropy(logits, batch["y"])

def compute_metrics(self, batch):
    preds = self.get_cache("logits").argmax(1)   # retrieve
    return {"acc": (preds == batch["y"]).float().mean().item()}
```

The cache is cleared automatically at the start of each phase, before `on_phase_start` fires — `clear_cache()` empties it by hand, should you ever need to. Use `get_cache(key, default=...)` to supply a fallback when the key may be absent.

---

## Custom Training Loop

When you need more control than `train()` provides, build your own loop using the building blocks:

```python
trainer.prepare_run()  # print env, save config, run setup(), optional resume

train = Phase("train", train_loader, training=True)
val   = Phase("val", val_loader)

for epoch, num_epochs in trainer.epoch_iterator():
    train_metrics = trainer.execute_phase(train, epoch=epoch)
    val_metrics   = trainer.execute_phase(val,   epoch=epoch)

    trainer.finalize_epoch(val_metrics.get(trainer.monitor))
    trainer.save_artifacts()   # checkpoints + metric plots + JSON export

    if trainer.should_stop_early():
        break
```

The loop is yours, so what `train()` wraps around it is not there: the [dashboard](dashboard.md), [`notify`](notifications.md), and the `on_run_start`, `on_run_end`, `on_exception`, `on_epoch_start` and `on_epoch_end` hooks belong to `train()` and do nothing here. Phase, step and checkpoint hooks, metrics, and checkpoints work as usual.

For step-level control:

```python
metrics = trainer.execute_phase(train, print_metrics=True)
metrics = trainer.execute_step(batch, val, print_metrics=True)
```

Both building blocks honor `accumulation_steps`: `execute_phase` flushes each cycle automatically, and `execute_step` updates the optimizer on every `accumulation_steps`-th `step` you pass:

```python
for i, batch in enumerate(train_loader, 1):
    trainer.execute_step(batch, train, step=i)
```

---

## Resetting

Composable building blocks for starting a *fresh* run without recreating the trainer — the same pieces `prepare_run()` calls internally when `resume=False` (see [`resume`](configuration.md#constructor-parameters)):

```python
trainer.reset_trainer()          # setup + training state + metrics + cache + RNGs + scaler
trainer.clear_artifacts()        # delete checkpoints/, metrics/, plots/, dashboard files from run_dir

# Or reset one piece at a time:
trainer.clear_setup()            # discard models/optimizer/scheduler; next ensure_setup() rebuilds them
trainer.ensure_setup()           # call setup() exactly once; a no-op on later calls
```

---

## State Inspection

```python
trainer.is_run_complete()            # True when current_epoch >= num_epochs
trainer.should_stop_early()          # True if patience is exhausted

trainer.current_epoch                # the epoch in progress, or the last one completed; 0 before the first
trainer.best_epoch                   # the epoch that set the best monitored value; None before any has
trainer.best_value                   # that value; None until a best epoch exists
trainer.optimizer                    # the registered optimizer, or None
trainer.scheduler                    # the registered scheduler, or None
trainer.total_steps                  # optimizer updates in the whole run; None until train() is called, or if a training loader has no length
```

The environment, model, and schedule tables are also available as plain dicts — the same values the console banner and the [dashboard](dashboard.md) are built from. `print_dict_tree` renders any dict in the trainer's own tree style:

```python
env      = trainer.get_env_summary()   # {"OS": "Ubuntu 22.04", "GPU": "cuda:0 …", …}
model    = trainer.get_model_summary() # {"encoder": "23,508,032 params", …}
schedule = trainer.get_schedule_summary(*phases)  # {"train": "training", "audit": "eval, every 3 epochs"}

trainer.print_dict_tree(env, header="🖥️  Environment")
```

The schedule is *not* in `config.json`: [phases](#phases) are arguments to `train()`, not to the constructor, so `from_config` could not pass them back. The file holds what reconstructs the trainer; the shape of an epoch is reported where the run reports everything else.

The environment summary stops where a *training framework's* knowledge stops — the machine, the Python runtime, the PyTorch stack. Which libraries (or dataset revisions, or commits) your result actually depends on is a property of your project, so a run declares them the same way it declares [config entries](configuration.md#saved-config) and [checkpoint extras](checkpointing.md#persisting-custom-state-extras-vs-hooks) — by adding them:

```python
from train4all import package_versions

trainer.update_env_summary(package_versions("timm", "transformers", "scikit-learn"))
trainer.update_env_summary({"commit": git_sha(), "dataset": DATA_REVISION})
```

`package_versions` takes distribution names as on PyPI (`scikit-learn`, not `sklearn`) and leaves out what is not installed, so one list is safe across machines. Added rows close the banner in the order declared, a key that collides with a computed row replaces it, and both the printed banner and the dashboard's Environment panel read from `get_env_summary()` — so an entry added once appears in both. Add them before `train()`: the banner is printed at the start of the run, ahead of `setup()`.

---

## Snapshot

Set `run_snapshot_dir` and `train()` mirrors `run_dir` there **after every epoch**, once that epoch's artifacts are on disk — so the copy is always a whole epoch, and a host that vanishes mid-run (a preemptible VM, a Colab session) leaves the checkpoints behind on durable storage:

```python
trainer = MyTrainer(
    num_epochs=50,
    run_dir="run",
    run_snapshot_dir="/mnt/gdrive/experiments/run",
)
trainer.train(...)   # every epoch is mirrored; no further wiring
```

Nothing is excluded by default — the checkpoints are exactly what a mirror exists to preserve. When the mirror should stay light, that is a standing property of the run rather than of one call — the per-epoch snapshot is unattended, and an argument only a hand-written call could reach would never touch it — so it is configured beside the directory:

```python
trainer = MyTrainer(
    num_epochs=50,
    run_dir="run",
    run_snapshot_dir="/mnt/gdrive/experiments/run",
    run_snapshot_exclude=["checkpoints"],  # every epoch: the metrics and plots alone
)
```

Call `snapshot_run()` yourself for a snapshot at any other moment. A bare call takes whatever the trainer is set to take — the same mirror the epoch loop takes — and `exclude` overrides that for the one call:

```python
trainer.snapshot_run()                          # the configured mirror
trainer.snapshot_run(exclude=["checkpoints"])   # this call only
trainer.snapshot_run(exclude=[])                # this call only: mirror everything
```

Repeating the mirror is cheap and safe by construction, which is what lets the loop take it unattended: only the files that changed are copied, each one is replaced atomically, and whatever the run no longer has is deleted **last**, once every copy is in place. So the mirror is never emptied and never holds a half-written file — interrupt the run at any moment and every file in it is whole, from this epoch or the previous one. A mirror that cleared itself before rewriting would instead be empty precisely when the host it guards against is the one that vanished.

The destination must lie outside `run_dir`; a mirror nested inside its own source would copy itself and grow on every epoch, so it is rejected.

---

## GPU Utilities

```python
trainer.print_gpu_temperature()  # reads temperature via nvidia-smi; warns above 85 °C
```
