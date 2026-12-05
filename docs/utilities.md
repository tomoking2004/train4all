# Utilities

`train4all.utils` holds the helpers the trainer is built from. Nothing here is needed to train — they are exported for reuse:

```python
from train4all.utils import TrainerLogger, print_dict_tree, remove_dir
```

| Name | Description |
| :-- | :-- |
| `MetricTable` | Type of the metric tables: `dict[metric, dict[phase, list[float]]]`. |
| `TrainerLogger` | The `log()` protocol the [`logger`](configuration.md#constructor-parameters) argument accepts. |
| `UnifiedLogger` | The default logger — console, plus a file in `run_dir`. |
| `LogLevel` | A log level: `"info"`, `"debug"`, or `"warn"`. |
| `Printer` | Type of a `print_fn` callback. |
| `print_dict_tree` | Render a nested dict as the `├─`/`└─` tree the trainer prints. |
| `separator_rule` | The horizontal rule drawn under a tree header. |
| `DEFAULT_KEY_WIDTH` | The `32` behind [`_KEY_WIDTH`](configuration.md#class-constants) — the one place the tree's column width is decided, so the trainer's tables and `Checkpoint.print_summary()` line up by reference rather than by coincidence. |
| `TIMESTAMP_FORMAT` | The `"%Y-%m-%d %H:%M:%S"` behind every wall-clock time the framework writes — the log file's `datefmt`, the trainer's *Training started at* line, and the dashboard's *started* / *updated* readouts. One format, so a run's console, its log, and its page cannot disagree. |
| `save_curves_plot` | Save labeled 1-D curves to a PNG — matplotlib, without pyplot's global state. |
| `get_metric_plot_title` | Build a plot title from metric name, phase name, and prefix. |
| `get_metric_plot_filename` | Build a plot filename from the same parts. |
| `write_json` | Write indented JSON, reporting a failed write through a `print_fn` instead of raising — a run's records are not worth losing the run over. Behind `save_config()` and [`export_epoch_metrics()`](metrics.md). |
| `atomic_replace` | Context manager yielding a temporary beside the destination that replaces it on a clean exit and is removed on any other — so a file is the whole old one or the whole new one, never the middle of a write. Behind `copy_file` and `Checkpoint.save`. |
| `copy_file` | Copy one file through that temporary, metadata included, so the destination is never partial. Behind `copy_dir` and every checkpoint copy — `best.pth`, the periodic checkpoint, `backup_checkpoint()`. |
| `copy_dir` | Recursive copy with an exclude list — the repeatable, atomic mirror [`snapshot_run()`](trainer.md#snapshot) is built on. Refuses a destination inside the source. |
| `remove_dir` | Recursive delete that clears read-only flags first. |
| `replace_dict_keys` | Rewrite substrings in nested dict keys — what `key_map` uses. |

Machine introspection lives in `train4all.utils.system` — the trainer delegates to it rather than knowing how to read a Windows registry key or initialize NVML, the same way it delegates the on-disk format to `Checkpoint`:

| Name | Description |
| :-- | :-- |
| `env_summary` | The environment table the console prints at the start of a run, as a dict — OS, CPU, RAM, disk, GPU, CUDA, Python, and the PyTorch stack. Behind [`get_env_summary()`](trainer.md#state-inspection). |
| `package_versions` | Installed versions of the named distributions, skipping what is absent — the dict [`update_env_summary()`](trainer.md#state-inspection) merges to put project libraries in the banner. |
| `os_name` | Distro on Linux, `macOS <ver>` on Darwin — not the kernel release. |
| `cpu_name` | CPU model, from the registry / `sysctl` / `/proc/cpuinfo` rather than the bare architecture. |
| `cuda_index` | The CUDA device index a `torch.device` resolves to. |
| `gpu_temperature` | Current GPU temperature in °C via `nvidia-smi`. Behind [`print_gpu_temperature()`](trainer.md#gpu-utilities). |
| `empty_cuda_cache` | `gc.collect()` + `torch.cuda.empty_cache()`. |
| `GpuProbe` | Cached GPU-memory readings for one device — NVML once, then an `nvidia-smi` fallback cached for [`_GPU_MEM_TTL_S`](configuration.md#class-constants) seconds, so a per-step progress bar costs one cheap lookup. |
