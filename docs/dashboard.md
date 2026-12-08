# Live Dashboard

Pass `dashboard=True` for a live, dependency-free dashboard in your browser. The run opens the page: where it is, how long is left, and two bars — the whole run, and the running epoch split by phase — that look the same at five epochs or fifty thousand. Beside the history stands a rail of live readings — the best monitored value and how long since it improved, a strip chart of the running phase's per-step loss, throughput, learning rate, GPU memory — followed by the run's start time, configuration, environment, and model. The history is an SVG chart per metric and a table of the latest epochs, with every epoch a click away as CSV; point at an epoch in a chart or the table and every chart reads that epoch.

The dashboard belongs to `train()`, which opens and closes it. A [custom loop](trainer.md#custom-training-loop) built from `prepare_run()` and `epoch_iterator()` gets no page, and there is no way yet to start one from such a loop.

The page says how a run ended — completed, stopped early, failed with its error, interrupted, or stopped answering — rather than leaving you to infer it. It can raise a browser notification at that moment — for a notice that reaches you with the page closed, see [Notifications](notifications.md). It follows your light/dark theme and embeds its data inline so it stays viewable offline.

<div align="center">
  <img alt="train4all dashboard — a completed run" src="../assets/dashboard-complete.png" width="100%">
</div>

> **Remote training** works headless and reports the remote GPU. From an editor (VS Code Remote-SSH, Dev Containers, WSL) it opens in your **local** browser automatically; over plain SSH, set `open_browser=False` and forward the port it prints (`ssh -L 8080:127.0.0.1:<port> …`).

```python
from train4all import BaseTrainer, DashboardConfig

trainer = MyTrainer(
    num_epochs=50,
    dashboard=DashboardConfig(
        poll_interval_ms=500,
        open_browser=True,
    ),
)
```

---

## DashboardConfig Parameters

Whether there is a dashboard at all is the trainer's `dashboard` argument, not a setting here.

| Parameter | Default | Description |
| :-- | :-- | :-- |
| `filename` | `"dashboard.html"` | HTML shell filename written inside `run_dir`. |
| `data_filename` | `"dashboard_data.json"` | JSON data file polled by the browser. |
| `poll_interval_ms` | `500` | Browser polling interval in milliseconds. |
| `open_browser` | `True` | Open in the system's default browser when training begins. |
| `stale_after_ms` | `30000` | Mark the run **Offline** after this many ms without a heartbeat. An absolute liveness timeout, independent of `poll_interval_ms` — size it above your slowest synchronous pause (large checkpoint saves, heavy plotting). |
| `serve` | `True` | Start a local HTTP server (required for Chrome/Edge on `file://` pages). |

`filename` and `data_filename` follow the same rules as the trainer's [output layout names](configuration.md#class-constants): each a plain name, and neither the same entry as another file or directory in `run_dir`.
