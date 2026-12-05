# Live Dashboard

Pass `use_dashboard=True` for a live, dependency-free dashboard in your browser. The run opens the page: where it is, how long is left, and two bars — the whole run, and the running epoch split by phase — that look the same at five epochs or fifty thousand. Beside the history stands a rail of live readings — the best monitored value and how long since it improved, a strip chart of the running phase's per-step loss, throughput, learning rate, GPU memory — followed by the run's start time, configuration, environment, and model. The history is an SVG chart per metric and a table of the latest epochs, with every epoch a click away as CSV; point at an epoch in a chart or the table and every chart reads that epoch.

The page says how a run ended — completed, stopped early, failed with its error, interrupted, or stopped answering — rather than leaving you to infer it. It can raise a browser notification at that moment — for a notice that reaches you with the page closed, see [Notifications](notifications.md). It follows your light/dark theme and embeds its data inline so it stays viewable offline.

<div align="center">
  <img alt="train4all dashboard — a completed run" src="../assets/dashboard-complete.png" width="100%">
</div>

> **Remote training** works headless and reports the remote GPU. From an editor (VS Code Remote-SSH, Dev Containers, WSL) it opens in your **local** browser automatically; over plain SSH, set `open_on_start=False` and forward the port it prints (`ssh -L 8080:127.0.0.1:<port> …`).

```python
from train4all import BaseTrainer, DashboardConfig

trainer = MyTrainer(
    num_epochs=50,
    use_dashboard=True,
    dashboard_config=DashboardConfig(
        poll_interval_ms=500,
        open_on_start=True,
    ),
)
```

---

## DashboardConfig Parameters

Whether there is a dashboard at all is `use_dashboard`, not a setting here.

| Parameter | Default | Description |
| :-- | :-- | :-- |
| `filename` | `"dashboard.html"` | HTML shell filename written inside `run_dir`. |
| `data_filename` | `"dashboard_data.json"` | JSON data file polled by the browser. |
| `poll_interval_ms` | `500` | Browser polling interval in milliseconds. |
| `open_on_start` | `True` | Open in the system's default browser when training begins. |
| `stale_after_ms` | `30000` | Mark the run **Offline** after this many ms without a heartbeat. An absolute liveness timeout, independent of `poll_interval_ms` — size it above your slowest synchronous pause (large checkpoint saves, heavy plotting). |
| `use_server` | `True` | Start a local HTTP server (required for Chrome/Edge on `file://` pages). |

---

## The Dashboard Engine

The trainer drives the dashboard for you. For anyone feeding the page from their own loop, the engine behind it is exported: `Dashboard` and `PhaseSpec`, both importable from `train4all`. They live in `train4all.dashboard`, a subsystem beside `train4all.trainer` rather than a helper under it, which also holds the page it writes (`style.css`, `shell.html`) as package data.

- `initialize()` writes the HTML shell once.
- `update()` overwrites a small JSON file the page polls.
- `finalize()` inlines that data into the page, so the page survives the process. `finalize(..., error=exc)` records a run that failed or was interrupted, with its reason, instead of a completed one.
- `mark_started()` sets the moment elapsed time is counted from.
- `heartbeat()` keeps a long synchronous pause from reading as *Offline*.
- `open_browser()` raises the page on demand.
- `url`, `path`, `active`, `elapsed`, and `poll_s` report where and how it is running.

`PhaseSpec` is the flat projection of a [`Phase`](trainer.md#phases) that the page renders a schedule from (`name`, `training`, `steps`, `every`).
