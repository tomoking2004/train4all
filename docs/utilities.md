# Utilities

Beside its main classes, `train4all` exports the types its signatures are written in, the default logger, and one helper. Nothing here is needed to train:

```python
from train4all import TrainerLogger, UnifiedLogger, package_versions
```

| Name | Description |
| :-- | :-- |
| `MetricTable` | Type of the metric tables: `dict[metric, dict[phase, list[float]]]`. |
| `ModuleSpec` | Type of a `targets` argument: a model, the name one is registered under, or a list of either. |
| `TrainerLogger` | The `log()` protocol the [`logger`](configuration.md#constructor-parameters) argument accepts. |
| `UnifiedLogger` | The default logger — console, plus a file in `run_dir`. |
| `LogLevel` | A log level: `"info"`, `"debug"`, or `"warning"`. |
| `Printer` | Type of a `print_fn` callback. |
| `package_versions` | Installed versions of the named distributions, skipping what is absent — the dict [`update_env_summary()`](trainer.md#state-inspection) merges to put project libraries in the banner. |

These, like every other name, are imported from `train4all` itself. The modules under it are private, and where a name lives there may change.
