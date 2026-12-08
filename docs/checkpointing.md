# Checkpointing

The trainer's checkpoint methods:

```python
# Saving
trainer.save_checkpoints()                                # latest + best + periodic, as the loop does
trainer.save_checkpoint("run/my_checkpoint.pth")          # full checkpoint at any path
trainer.save_weights("run/weights_only.pth")              # model weights only
trainer.backup_checkpoint("run/checkpoints/latest.pth")   # copy with .bak suffix

# Loading
trainer.load_latest_checkpoint()                          # load checkpoints/latest.pth
trainer.load_best_checkpoint()                            # full restore — rewinds to the best epoch
trainer.load_best_weights()                               # best weights only — no rewind (test uses this)
trainer.load_checkpoint("run/my_checkpoint.pth")          # full checkpoint from any path
trainer.load_weights("run/weights_only.pth")              # weights only, skip optimizer state

# Rename state-dict keys on the fly (useful when the model architecture changed).
trainer.load_checkpoint("old.pth", key_map={"old_prefix.": "new_prefix."})

# A file holding types beyond tensors and plain containers (see "Loading Safely").
trainer.load_checkpoint("run/my_checkpoint.pth", trusted=True)

# Querying
trainer.has_latest_checkpoint()
trainer.has_best_checkpoint()
path = trainer.get_latest_checkpoint_path()
path = trainer.get_best_checkpoint_path()
path = trainer.get_checkpoint_path("epoch_10")            # checkpoints/epoch_10.pth

# Extras
trainer.exclude_from_checkpoint("encoder")                # omit a model from future saves
trainer.update_checkpoint_extras({"notes": "baseline"})   # embed custom data in the file
extras = trainer.get_checkpoint_extras()                  # read it back (restored on load)
```

`save_checkpoints()` serializes the state once, into `latest.pth`; `best.pth` and the periodic checkpoint are byte-for-byte copies of it, so a large model pays for one `torch.save` per epoch however many files the epoch produces. Every checkpoint file is written through a temporary beside it that replaces the destination only once complete, so a run interrupted mid-write leaves the previous `latest.pth` for `resume`, never a truncated one — and a write that failed is never the source of a copy, so a stale `latest.pth` cannot pass for this epoch's `best.pth`.

---

## Persisting Custom State: `extras` vs. Hooks

Two mechanisms embed your own data in a checkpoint. They are complementary — pick by whether the data is static metadata or dynamic state:

| | `update_checkpoint_extras()` | `on_save_checkpoint()` / `on_load_checkpoint()` |
| :-- | :-- | :-- |
| Nature | **Declarative** — set the value once, when you know it | **Imperative** — runs on every save, capturing the current value |
| Scope | Rides along with **full *and* weights-only** saves | **Full checkpoints only** |
| Round-trip | Automatic (restored into `get_checkpoint_extras()`) | You write the paired save/load logic yourself |
| Best for | Static metadata: git SHA, class names, normalization constants, dataset version | Dynamic state needing custom serialization: EMA weights, RNG state, replay buffers |

```python
def setup(self):
    ...
    self.update_checkpoint_extras({"class_names": CLASSES})   # static — set once

def on_save_checkpoint(self, checkpoint):
    checkpoint.custom["ema"] = self.ema.state_dict()          # dynamic — captured each save

def on_load_checkpoint(self, checkpoint):
    if "ema" in checkpoint.custom:
        self.ema.load_state_dict(checkpoint.custom["ema"])
```

The hook receives a [`Checkpoint`](#inspecting-a-checkpoint): your own state lives in its `custom` dict, apart from the keys the format reserves, and the typed accessors (`checkpoint.models`, `checkpoint.optimizer_state`, ...) read the rest. Keep `custom` to tensors and plain containers, so the file still [loads safely](#loading-safely).

---

## Loading Safely

Loading is safe by default: a checkpoint is read with `torch.load(weights_only=True)`, which rebuilds tensors and plain containers (dicts, lists, numbers, strings) and nothing else, so opening a file cannot run code the file carries. A file holding any other type — a `pathlib.Path`, a NumPy array, a dataclass instance — is refused with `pickle.UnpicklingError`. Two ways to read it:

```python
import torch

# Allow your own types — the safe loader then rebuilds them, and nothing else.
torch.serialization.add_safe_globals([MyState])
trainer.load_checkpoint("run/my_checkpoint.pth")

# Or, for a file you trust, unpickle whatever it holds (this can execute arbitrary code).
trainer.load_checkpoint("run/my_checkpoint.pth", trusted=True)
Checkpoint.load("run/my_checkpoint.pth", trusted=True)
```

`load_weights()` takes `trusted` too. Every load the trainer starts itself — resuming at the start of `train()`, `load_latest_checkpoint()`, `load_best_checkpoint()`, `load_best_weights()`, `test(use_best=True)` — is always the safe load. An explicit load that fails only warns, with a hint toward the two options above; but with `resume=True`, a `latest.pth` that exists and cannot be read (corrupt, or holding a type the safe loader refuses) raises `RuntimeError` rather than quietly starting over. No `latest.pth` is a fresh start.

### Format version

Every checkpoint file carries a `version` key, and the one a save writes is `Checkpoint.VERSION` (`"1"`). The trainer loads a file of that version only. Every load it starts — `resume=True`, `load_checkpoint()`, `load_weights()`, `load_latest_checkpoint()`, `load_best_checkpoint()`, `load_best_weights()`, `test(use_best=True)` — refuses any other: a different version, no `version` key, or a `version` that is not the string `"1"` (the integer `1`, say). The refusal is whole. No weights, extras, optimizer, scheduler, training state or metrics go in, and `on_load_checkpoint()` is not called, because another format's keys are not this one's and loading the ones that happened to match would leave the rest behind without a word.

A refused file is handled like an unreadable one: `resume=True` raises `RuntimeError`, and an explicit load warns and returns without changing anything.

```
Failed to load checkpoint 'run/checkpoints/latest.pth': the file carries format version '1.1', and this train4all loads version '1' only. Checkpoint.load() still opens it, to inspect it or to take its weights from .models by hand.
```

`Checkpoint.load()` opens a file of any version, or none, so you can still [inspect it](#inspecting-a-checkpoint) and read its weights out of `ckpt.models` yourself.

Metric values are made plain `float`s before they are recorded, so a NumPy scalar from `compute_metrics()` never makes a checkpoint unreadable to the safe loader.

---

## Inspecting a Checkpoint

`Checkpoint` reads a saved file and exposes its contents — **no model, no subclass, no abstract methods**. It is also the single source of truth for the on-disk format, so a trainer and an inspector never disagree about the schema.

```python
from train4all import Checkpoint

ckpt = Checkpoint.load("run/checkpoints/best.pth")   # map_location="cpu"; safe load unless trusted=True
ckpt.print_summary()                  # tree: version, models + param counts, components, training state, metrics
ckpt.summary()                        # the same overview, as a plain dict

ckpt.version                          # on-disk format version (Checkpoint.VERSION is what a save stamps)
ckpt.models["encoder"]                # a raw state dict — no architecture required
ckpt.model_summary()                  # {name: {"parameters": int, "tensors": int}}
ckpt.training_state["best_epoch"]     # current_epoch, best_value, best_epoch, epochs_no_improve
ckpt.extras                           # custom metadata embedded via update_checkpoint_extras()
ckpt.metrics                          # recorded {"epoch": ..., "step": ...}
ckpt.metric_names()                   # sorted union of metric names across both tables
ckpt.optimizer_state                  # None for a weights-only checkpoint
ckpt.scheduler_state                  # likewise
ckpt.scaler_state                     # likewise
ckpt.custom                           # your own state, written in on_save_checkpoint()
ckpt.raw                              # the underlying dict, for anything not surfaced above
```
