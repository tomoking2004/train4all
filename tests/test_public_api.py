"""What `train4all` promises, and that the documentation says all of it.

The promise is the names importable from `train4all` itself — nothing under it is public —
and the README and the pages under `docs/` are the API reference, so every one of those
names must appear in them.

This is the documentation invariant made executable: add a public method and the
suite fails until the documentation says what it does. Without it, "the docs are complete"
is a claim that decays silently from the first commit after anyone checks.
"""

import inspect
import pathlib
import pkgutil
import re

import pytest

import train4all
from train4all import BaseTrainer, Checkpoint, DashboardConfig, Phase

ROOT = pathlib.Path(__file__).resolve().parent.parent
REFERENCE = "\n".join(
    page.read_text(encoding="utf-8")
    for page in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
)


def documented(name: str) -> bool:
    # The reference writes these as ``trainer.save_checkpoint(...)`` / ``ckpt.models``,
    # so a leading dot is a mention. A trailing word character is not.
    return re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", REFERENCE) is not None


def public_surface(cls: type) -> list[str]:
    """Every public name a user calls or reads on the class — methods and properties
    alike, since a property is as public as the method it replaced."""
    return sorted(
        n for n in dir(cls)
        if not n.startswith("_")
        and (callable(attr := getattr(cls, n, None)) or isinstance(attr, property))
    )


def public_members(cls: type) -> list[str]:
    return sorted(n for n in dir(cls) if not n.startswith("_"))


def class_constants(*, public: bool) -> list[str]:
    """The upper-case, non-callable class attributes: those without the underscore
    (the output layout, meant to be overridden) or those with it (internal tunables)."""
    return sorted(
        n for n, v in vars(BaseTrainer).items()
        if n.lstrip("_").isupper() and n.startswith("_") != public and not callable(v)
    )


OVERRIDE_POINTS = {
    "setup", "compute_loss", "compute_metrics", "compute_test_metrics", "get_batch_weight",
}


def public_callables() -> dict[str, object]:
    """What `BaseTrainer` defines itself as a public method — properties and constants
    excluded — as it sits in the class body, so a static or class method keeps its wrapper."""
    return {
        n: v for n, v in vars(BaseTrainer).items()
        if not n.startswith("_")
        and (callable(v) or isinstance(v, (classmethod, staticmethod)))
        and not isinstance(v, property)
    }


@pytest.mark.parametrize("name", sorted(train4all.__all__))
def test_the_package_exports_are_documented(name):
    assert documented(name), f"train4all.{name} is exported but absent from the documentation"


def test_the_package_exports_exactly_what_it_promises():
    assert sorted(train4all.__all__) == [
        "BaseTrainer", "Checkpoint", "DashboardConfig", "LogLevel", "MetricFn", "MetricStore",
        "MetricTable", "ModuleSpec", "Notice", "Phase", "Printer", "TrainerLogger",
        "UnifiedLogger", "__version__", "package_versions",
    ]
    for name in train4all.__all__:
        assert hasattr(train4all, name), f"train4all.__all__ lists {name}, which is not there"


def test_nothing_below_the_package_is_public():
    """`from train4all import ...` is the one import path promised, so every module under
    the package carries the underscore that says it may move."""
    public = [m.name for m in pkgutil.iter_modules(train4all.__path__) if not m.name.startswith("_")]
    assert not public, f"public modules under train4all: {public}"


@pytest.mark.parametrize("name", public_surface(BaseTrainer))
def test_the_trainer_surface_is_documented(name):
    assert documented(name), f"BaseTrainer.{name} is public but absent from the documentation"


@pytest.mark.parametrize("name", public_members(Checkpoint))
def test_the_checkpoint_members_are_documented(name):
    assert documented(name), f"Checkpoint.{name} is public but absent from the documentation"


@pytest.mark.parametrize("name", public_members(Phase))
def test_the_phase_members_are_documented(name):
    assert documented(name), f"Phase.{name} is public but absent from the documentation"


@pytest.mark.parametrize(
    "name", [p for p in inspect.signature(BaseTrainer.__init__).parameters if p != "self"]
)
def test_every_constructor_argument_is_documented(name):
    assert documented(name), f"BaseTrainer({name}=...) is absent from the documentation"


@pytest.mark.parametrize("name", class_constants(public=True))
def test_every_public_class_constant_is_documented(name):
    assert documented(name), f"BaseTrainer.{name} is overridable but absent from the documentation"


@pytest.mark.parametrize("name", class_constants(public=False))
def test_no_internal_class_constant_is_documented(name):
    assert not documented(name), f"BaseTrainer.{name} is internal but the documentation names it"


def test_the_class_constants_are_found_on_both_sides():
    """The two parametrized tests above are vacuous if the split finds nothing."""
    assert len(class_constants(public=True)) == 9
    assert {"_KEY_WIDTH", "_DASH_THROTTLE_S"} <= set(class_constants(public=False))


def test_every_public_method_is_final_except_the_override_points():
    methods = public_callables()
    hooks = {n for n in methods if n.startswith("on_")}
    assert set(methods) >= OVERRIDE_POINTS and hooks, "the override points were not found"

    open_ = sorted(n for n, v in methods.items() if getattr(v, "__final__", False) is not True)
    assert open_ == sorted(OVERRIDE_POINTS | hooks)


@pytest.mark.parametrize("name", sorted(DashboardConfig.__dataclass_fields__))
def test_every_dashboard_setting_is_documented(name):
    assert documented(name), f"DashboardConfig.{name} is absent from the documentation"


def test_phase_has_no_field_called_metrics():
    """`metrics` means metric *values* everywhere in the framework; the phase holds a
    *function*, and calling it `metrics` was the collision this rename removed."""
    assert "metrics" not in Phase.__dataclass_fields__
    assert "metric_fn" in Phase.__dataclass_fields__


def test_the_version_is_resolved_in_exactly_one_place():
    from train4all import _version
    from train4all._dashboard import engine

    assert train4all.__version__ is _version.__version__
    assert engine.__version__ is _version.__version__
