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
    checkpoint["ema"] = self.ema.state_dict()                 # dynamic — captured each save

def on_load_checkpoint(self, checkpoint):
    if "ema" in checkpoint:
        self.ema.load_state_dict(checkpoint["ema"])
```

The hook receives a [`Checkpoint`](#inspecting-a-checkpoint): index it like a dict (`checkpoint["ema"]`, `"ema" in checkpoint`) or reach for its typed accessors.

---

## Inspecting a Checkpoint

`Checkpoint` reads a saved file and exposes its contents — **no model, no subclass, no abstract methods**. It is also the single source of truth for the on-disk format, so a trainer and an inspector never disagree about the schema.

```python
from train4all import Checkpoint

ckpt = Checkpoint.load("run/checkpoints/best.pth")   # map_location="cpu" by default
ckpt.print_summary()                  # tree: version, models + param counts, components, training state, metrics
ckpt.summary()                        # the same overview, as a plain dict

ckpt.version                          # on-disk format version (Checkpoint.VERSION is what a save stamps)
ckpt.models["encoder"]                # a raw state dict — no architecture required
ckpt.model_summary()                  # {name: {"parameters": int, "tensors": int}}
ckpt.training_state["best_epoch"]     # legacy key names normalized automatically
ckpt.extras                           # custom metadata embedded via update_checkpoint_extras()
ckpt.metrics                          # recorded {"epoch_metrics": ..., "step_metrics": ...}
ckpt.metric_names()                   # sorted union of metric names across both tables
ckpt.optimizer_state                  # None for a weights-only checkpoint
ckpt.scheduler_state                  # likewise
ckpt.scaler_state                     # likewise
ckpt.raw                              # the underlying dict, for anything not surfaced above
```
