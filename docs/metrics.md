# Metrics

The trainer's metric methods:

```python
# Epoch-level
table = trainer.get_epoch_metrics()                       # dict[metric, dict[phase, list[float]]]
table = trainer.get_epoch_metrics(metric_names=["loss"], phase_names=["val"])
path  = trainer.export_epoch_metrics()                    # writes metrics/epoch_metrics.json
        trainer.save_epoch_metric_plots()                 # writes plots/*.png via matplotlib

# Step-level (requires record_step_metrics=True)
table = trainer.get_step_metrics()
table = trainer.get_step_metrics(phase_names=["train"])
path  = trainer.export_step_metrics()                     # writes metrics/step_metrics.json
        trainer.save_step_metric_plots()

# Resetting
trainer.clear_metrics()                                   # reset both epoch and step tables

# Output paths
trainer.get_epoch_metrics_path()                          # run/metrics/epoch_metrics.json
trainer.get_step_metrics_path()                           # run/metrics/step_metrics.json
trainer.get_metrics_path("custom")                        # run/metrics/custom.json
trainer.get_metric_plot_path("loss", phase_name="train", prefix="step")
                                                          # run/plots/step_loss_train.png
```

---

## Weighted Averaging

Epoch metrics are sample-weighted averages — `Σ(metric × weight) / Σweight` across the steps in an epoch — so uneven final batches are weighted correctly. Each batch's weight defaults to its sample count; override `get_batch_weight` to weight by the loss's denominator instead, e.g. the supervised-token count for a language/vision-language model whose loss is a mean over `labels != -100`. The same weight also normalizes the accumulated gradient when `accumulation_steps > 1`, so loss and gradient stay consistently weighted:

```python
def get_batch_weight(self, batch: Any) -> int:
    # HF LM/VLM loss is a mean over labels != -100; weight must match.
    return int((batch["labels"] != -100).sum())
```

---

## Reading a Run's Metrics

`MetricStore` owns the two tables and everything done to them — recording, filtering, the weighted averaging above, JSON export, and the curve plots. The methods listed above are the trainer's verbs for it, so a trainer and a reader never disagree about what a metric table is.

It also reads an exported run back, with **no model, no subclass, and no trainer**:

```python
from train4all import MetricStore

store = MetricStore.load("run/metrics/epoch_metrics.json")   # step= reads the other file
store.print_summary()              # tree: each table's metrics, and how many points per phase
store.summary()                    # the same overview, as a plain dict

store.epoch["loss"]["val"]         # [0.9107, 0.7412, 0.6339, …] — the table itself, not a copy
store.step                         # the step-level table, empty unless one was loaded
store.epoch_table(metric_names=["loss"], phase_names=["val"])   # a filtered copy; step_table() likewise
store.metric_names()               # sorted union of metric names across both tables
store.latest()                     # {"loss": "train=0.3104  val=0.6339"} — what the console banner shows
store.path                         # the file it was loaded from, or None for a live one
```

Recording and writing are the same methods the trainer calls, so a [custom loop](trainer.md#custom-training-loop) can drive one directly:

```python
from pathlib import Path

store = MetricStore()
store.record_epoch({"loss": 0.6339}, "val")     # record_step() for the step table
store.export_epoch("run/metrics/epoch_metrics.json")          # export_step() likewise
store.save_epoch_plots(lambda metric: Path("run/plots") / f"{metric}.png")
                                                # save_step_plots() takes (metric, phase_name=)
store.clear()                                   # drop both tables

# The weighted averaging above, as the two steps a loop needs
accumulated: dict[str, float] = {}
MetricStore.accumulate(accumulated, {"loss": 0.7}, weight=32)
MetricStore.average(accumulated, 32)            # {"loss": 0.7}
```

Where a file goes is not the store's decision. A run directory's layout belongs to the trainer that owns it, so every method that writes is handed the path — or, for one plot per metric, the function that builds one. That is why `save_epoch_plots` takes a callable rather than a directory, and why the trainer hands it `get_metric_plot_path` from the list above.
