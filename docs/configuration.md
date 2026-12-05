# Configuration

## Constructor Parameters

Every parameter is optional, and all except `num_epochs` are **keyword-only**, so order never matters. The ones that shape the result are saved to `config.json` when you set them, and [`from_config`](#saved-config) rebuilds the trainer from that file.

| Parameter | Default | Description |
| :-- | :-- | :-- |
| `num_epochs` | `None` | Total training epochs. Required by `train()`; leave unset to only evaluate (`test()`) or inspect checkpoints. |
| `batch_size` | `None` | Informational; accessible in `setup()` as `self.batch_size`. |
| `learning_rate` | `None` | Scalar, or a dict keyed by model name for [per-model param groups](trainer.md#setup-helpers); available as `self.learning_rate` in `setup()`. Leave unset for learning-rate-free optimizers (e.g. Prodigy, D-Adaptation, Schedule-Free); **pass it explicitly for optimizers that need one** (e.g. Adam, SGD), since `self.learning_rate` is `None` until you do. |
| `max_grad_norm` | `None` | Clip the global gradient norm to this value before each optimizer step. Disabled when `None`. Correct under fp16 AMP — gradients are unscaled first. |
| `accumulation_steps` | `1` | Accumulate gradients over this many steps before each optimizer update, simulating a larger effective batch with no extra memory. The accumulation is normalized as `Σ wᵢ∇Lᵢ / Σ wᵢ` with weights from `get_batch_weight`; this is the true mean over the effective batch only when the weight matches the loss's denominator (override `get_batch_weight` to return the token count for per-token losses — the default sample count fits a per-sample mean). For known-length loaders the last partial cycle of each epoch is always flushed. |
| `amp` | `None` | Automatic mixed precision. `None` auto-enables bf16 on CUDA (no-op on CPU/MPS); `True`/`"bf16"`/`"fp16"` requests it explicitly (warns if the device is not CUDA); `False` forces full precision. |
| `tf32` | `None` | Allow TF32 fp32 matmuls/convolutions and the cuDNN autotuner on CUDA (Ampere+). `None` auto-enables it only when `seed` is unset (speed when not reproducing); `True`/`False` force it. CUDA-only; complementary to `amp`. |
| `patience` | `None` | Early-stopping patience in epochs. Disabled when `None`. |
| `monitor` | `"loss"` | Metric driving best-checkpoint selection and early stopping. |
| `monitor_mode` | `"min"` | `"min"` (lower is better, e.g. loss) or `"max"` (higher is better, e.g. accuracy). |
| `monitor_phase` | `"val"` | The [phase](trainer.md#phases) `monitor` is read from. Just a name — any phase in the schedule can drive selection and early stopping. |
| `device` | `None` | `"cuda"`, `"cuda:1"`, `"mps"`, or `"cpu"`. Auto-detected when `None` — prefers CUDA, then MPS, then CPU. On a multi-GPU machine, pick a specific GPU with `"cuda:<index>"`. |
| `seed` | `None` | Global random seed for Python, NumPy, and PyTorch. |
| `run_dir` | `"run"` | Output directory for checkpoints, metrics, logs, and plots. |
| `run_snapshot_dir` | `None` | Mirror directory for `run_dir`. When set, `train()` [snapshots](trainer.md#snapshot) the run there after every epoch. Must lie outside `run_dir`. |
| `run_snapshot_exclude` | `None` | Top-level entries left out of every [snapshot](trainer.md#snapshot) — e.g. `["checkpoints"]` to mirror the metrics and plots alone. `None` excludes nothing. Applies to the per-epoch mirror too; `snapshot_run(exclude=...)` overrides it for a single call. |
| `resume` | `True` | Resume from `latest.pth` at the start of training. When `False`, `prepare_training()` first clears the run's previous artifacts (`checkpoints/`, `metrics/`, `plots/`, and dashboard files) and starts a fresh log, so a fresh run never inherits stale files — `config.json` and any user files in `run_dir` are kept, and evaluation-only flows (calling `test()` without training) are unaffected. |
| `save_interval` | `None` | Save a periodic checkpoint every N epochs. |
| `record_step_metrics` | `False` | Record per-step metrics. The master switch; each phase decides whether it takes part via `Phase.record_steps`, which defaults to the training phases. |
| `step_metric_names` | `None` | Subset of metric names to record at the step level. `None` records all. |
| `pbar_metric_names` | `None` | Metric names shown in the tqdm postfix. `None` hides all metrics (GPU memory still shown on CUDA). |
| `use_progress_bar` | `True` | Show tqdm progress bars during epoch iteration. |
| `debug_mode` | `False` | Enable debug-level logging. |
| `logger` | `None` | Any object satisfying the `TrainerLogger` protocol (a `log()` method); a default `UnifiedLogger` is created if `None`. |
| `use_dashboard` | `False` | Enable the [live web dashboard](dashboard.md). |
| `dashboard_config` | `None` | Dashboard appearance and behavior ([`DashboardConfig`](dashboard.md#dashboardconfig-parameters)). |
| `notify` | `None` | A function called once, with a `Notice` (a `title` and a `body`), when a run that `train()` started ends — finished, stopped early, failed, or interrupted. See [Notifications](notifications.md). |

---

## Class Constants

Settings that belong to a trainer *type* rather than to a run — the run's output layout and the console/dashboard tuning — are **class constants**, not constructor arguments. They are set once per trainer, so override them in your subclass:

```python
class MyTrainer(BaseTrainer):
    _CHECKPOINTS_DIRNAME = "ckpt"   # run/ckpt/ instead of run/checkpoints/
    _KEY_WIDTH = 40
```

| Constant | Default | Description |
| :-- | :-- | :-- |
| `_CHECKPOINTS_DIRNAME` | `"checkpoints"` | Checkpoint subdirectory of `run_dir`. |
| `_METRICS_DIRNAME` | `"metrics"` | Metrics subdirectory of `run_dir`. |
| `_PLOTS_DIRNAME` | `"plots"` | Plots subdirectory of `run_dir`. |
| `_LOG_FILENAME` | `"log.txt"` | Console log written inside `run_dir`. |
| `_CONFIG_FILENAME` | `"config.json"` | The file [`from_config`](#saved-config) reads back. |
| `_CHECKPOINT_LATEST` | `"latest"` | Stem of the every-epoch checkpoint (`latest.pth`). |
| `_CHECKPOINT_BEST` | `"best"` | Stem of the best-epoch checkpoint (`best.pth`). |
| `_METRICS_EPOCH` | `"epoch_metrics"` | Stem of the epoch-metrics JSON export. |
| `_METRICS_STEP` | `"step_metrics"` | Stem of the step-metrics JSON export. |
| `_TEST_PHASE` | `"test"` | Name of the [phase](trainer.md#phases) the `test(loader)` shorthand builds. Pass `test()` a `Phase` to name it anything else. |
| `_GPU_TEMP_WARN_C` | `85` | `print_gpu_temperature()` warns above this, in °C. |
| `_GPU_MEM_TTL_S` | `2.0` | Seconds an `nvidia-smi` memory reading stays cached. |
| `_KEY_WIDTH` | `32` | Column width for printed metric and summary tables. |
| `_KEEP_PROGRESS_BAR` | `False` | Keep tqdm bars on screen after each epoch completes. |
| `_DASH_THROTTLE_S` | `0.5` | Minimum seconds between dashboard step writes. |
| `_DASH_EXTRA_WAIT_S` | `0.5` | Extra wait after the dashboard is finalized. |

---

## Saved Config

```python
# Merge custom entries into the trainer config (persisted in config.json).
trainer.update_config({"experiment": "baseline", "tag": "v1"})
trainer.save_config()

path = trainer.get_config_path()     # run/config.json
```

`config.json` is the one run artifact that lives *outside* the checkpoint — everything else (metrics, plots) reconstructs from the `.pth`. `from_config` is its inverse, rebuilding an equivalently configured trainer straight from the file:

```python
trainer = MyTrainer.from_config("run")                # or "run/config.json"
trainer = MyTrainer.from_config("run", device="cpu")  # overrides replace file values
```

The file records **only the reproducibility-relevant arguments you actually customized** — anything left at its default is omitted, and purely operational arguments like `run_dir` are left out to fall back to their defaults. The **resolved `device`** is pinned too (e.g. `"cuda:0"`), so a reload targets the same hardware for exact reproduction and fails loudly on a host that lacks it; pass `device=` to retarget.

Only `BaseTrainer` constructor arguments are consumed, so custom metadata added via `update_config` is ignored; a subclass's own constructor arguments (model hyperparameters, …) are not in the base config and must be passed as overrides.
