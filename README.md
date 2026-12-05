<div align="center">

# train4all

English | [日本語](README.ja.md)

[![CI](https://github.com/tomoking2004/train4all/actions/workflows/ci.yml/badge.svg)](https://github.com/tomoking2004/train4all/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-%E2%89%A53.12-blue)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.0-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Version](https://img.shields.io/badge/version-0.12.0-informational)

**Implement three methods. Get a complete training loop.**

<picture>
  <source media="(prefers-color-scheme: dark)"  srcset="assets/dashboard-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/dashboard-light.png">
  <img alt="train4all live training dashboard" src="assets/dashboard-dark.png" width="100%">
</picture>

</div>

---

train4all is a minimal PyTorch training framework. Subclass `BaseTrainer`, implement `setup()`, `compute_loss()`, and `compute_metrics()` — the framework handles checkpointing, early stopping, metrics, logging, and a live web dashboard automatically.

**Features at a glance**

- **Zero boilerplate** — one subclass, three methods, full training loop
- **Composable epochs** — an epoch is whatever sequence of [`Phase`](docs/trainer.md#phases) objects you pass to `train()`; drop in a phase that measures expensive metrics on a subset of the training data every N epochs, and everything downstream (curves, dashboard, early stopping) follows
- **Mixed precision** — automatic bf16 AMP on CUDA by default for lower VRAM and faster steps; opt into `"fp16"` for older cards or disable with `amp=False`. TF32 + cuDNN autotuner switch on automatically for unseeded runs (`tf32`)
- **Scaling on small GPUs** — gradient accumulation (`accumulation_steps`) simulates a larger effective batch at no extra memory cost, and per-model `torch.compile` (`compile=True`) unlocks graph-level speedups
- **Automatic checkpointing** — `latest.pth` after every epoch and `best.pth` whenever the monitored metric improves; periodic saves every N epochs, plus a standalone `Checkpoint` reader to inspect any file with no model or subclass
- **Early stopping** — patience-based on any `monitor` metric (`min`/`max` mode), with automatic best-checkpoint tracking
- **Live web dashboard** — a self-contained, dependency-free page: progress through the run and through the epoch's phases, time left, live readings, a per-step loss strip, a chart and a table of every metric, light & dark themes
- **Flexible metrics** — epoch- and step-level recording, JSON export, matplotlib curve plots
- **Snapshot sync** — a mirror of `run_dir` at any path, for cloud-backed storage during long runs
- **Lifecycle hooks** — 14 hook points to inject logic at any stage without subclassing the loop
- **Step cache** — tensors shared between `compute_loss` and `compute_metrics`, with no extra forward pass

---

## Installation

```bash
pip install git+https://github.com/tomoking2004/train4all.git
```

```python
import train4all

train4all.__version__    # the installed version
```

The first command tracks `main`. Every version is tagged and carries [release notes](https://github.com/tomoking2004/train4all/releases) describing what changed and why; append a tag to pin one:

```bash
pip install git+https://github.com/tomoking2004/train4all.git@v0.12.0
```

---

## Quick Start

The example trains on MNIST, so it needs `torchvision` as well — `pip install torchvision`. train4all itself never imports it, and so does not depend on it.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from train4all import BaseTrainer, Phase

BATCH_SIZE = 256


class MyTrainer(BaseTrainer):
    def setup(self):
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256,  64), nn.ReLU(),
        )
        self.head = nn.Linear(64, 10)

        self.set_models({"encoder": self.encoder, "head": self.head})
        self.set_optimizer(torch.optim.Adam)

    def compute_loss(self, batch):
        x, y = batch
        logits = self.head(self.encoder(x))
        self.set_cache("logits", logits.detach())
        return F.cross_entropy(logits, y)

    def compute_metrics(self, batch):
        _, y = batch
        preds = self.get_cache("logits").argmax(dim=1)
        return {"accuracy": (preds == y).float().mean().item()}


def make_loader(dataset, shuffle: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def mnist(train: bool):
    return datasets.MNIST("data", train=train, download=True, transform=transforms.ToTensor())


train_set, val_set = random_split(
    mnist(train=True), [55_000, 5_000], generator=torch.Generator().manual_seed(0)
)

trainer = MyTrainer(
    num_epochs=5, batch_size=BATCH_SIZE, learning_rate=1e-3, seed=0,
    run_dir="run", use_dashboard=True,
)
trainer.train(
    Phase("train", make_loader(train_set, shuffle=True), training=True),
    Phase("val", make_loader(val_set)),
)
trainer.test(make_loader(mnist(train=False)), use_best=True)
```

Running it opens the [live dashboard](docs/dashboard.md) and streams a clean console log — a reproducibility banner (environment, resolved config, model, optimization, status), the shape of an epoch, then a per-phase metric table and automatic checkpoint saves on every epoch. This is that run, verbatim:

<div align="center">
  <img alt="train4all console output — reproducibility banner and the first epoch" src="assets/logs.png" width="62%">
</div>

---

## Documentation

| Guide | What it covers |
| :-- | :-- |
| [The Trainer](docs/trainer.md) | The methods you implement, phases, `train()` and `test()`, setup helpers, model management, lifecycle hooks, the step cache, custom loops, resetting, state inspection, snapshots, GPU utilities |
| [Configuration](docs/configuration.md) | Every constructor parameter and class constant; saving a config and rebuilding a trainer from it |
| [Checkpointing](docs/checkpointing.md) | Saving, loading, persisting custom state, and reading a checkpoint with no model or subclass |
| [Metrics](docs/metrics.md) | Epoch- and step-level recording, weighted averaging, export, and reading a run's metrics back |
| [Live Dashboard](docs/dashboard.md) | What the page shows, every `DashboardConfig` setting, and driving the page from your own loop |
| [Notifications](docs/notifications.md) | The `notify` function, what a notice says, and examples that send it by mail, to a phone, or to a chat |
| [Utilities](docs/utilities.md) | The helpers in `train4all.utils` |

---

## Contributing

Setting up a checkout, running the checks, and regenerating the images: see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

[MIT](LICENSE) © 2026 tomoking2004
