"""The names a run's files go under are checked when the trainer is built.

The trainer deletes what these names point at (a fresh run clears ``metrics/``,
``checkpoints/`` and ``plots/``), so a name that reaches outside its own entry — or
that is ``run_dir`` itself — must never get as far as touching the disk. Nothing here
runs a deletion: a bad layout has to fail in ``__init__``, before ``run_dir`` exists.
"""

import pytest
from conftest import TinyTrainer

from train4all import BaseTrainer, DashboardConfig

CONSTANTS = [
    "CHECKPOINTS_DIRNAME", "METRICS_DIRNAME", "PLOTS_DIRNAME", "LOG_FILENAME",
    "CONFIG_FILENAME", "LATEST_CHECKPOINT_STEM", "BEST_CHECKPOINT_STEM",
    "EPOCH_METRICS_STEM", "STEP_METRICS_STEM",
]

NOT_PLAIN = [
    "", ".", "..", "a/b", "a\\b", "/abs", "..\\x", "C:", "C:x", "a:b",
    "a<b", "a>b", 'a"b', "a|b", "a?b", "a*b", "a\x00b", "a\nb", "a\tb", "\x1f",
    " plots", "plots ", "plots.", "plots..",
    None, 1, b"plots", ("a",),
]


def build(run_dir, *, dashboard=False, **constants):
    sub = type("Sub", (TinyTrainer,), constants)
    return sub(run_dir=run_dir, progress_bar=False, dashboard=dashboard)


def quiet(**fields) -> DashboardConfig:
    return DashboardConfig(open_browser=False, serve=False, **fields)


@pytest.mark.parametrize("name", CONSTANTS)
@pytest.mark.parametrize("bad", NOT_PLAIN, ids=repr)
def test_a_constant_that_is_not_a_plain_name_is_refused(run_dir, name, bad):
    with pytest.raises(ValueError, match=rf"Sub\.{name} must be a plain file or directory name"):
        build(run_dir, **{name: bad})
    assert not run_dir.exists()


def test_the_message_shows_the_value(run_dir):
    with pytest.raises(ValueError, match=r"Sub\.METRICS_DIRNAME must be a plain .*; got ''"):
        build(run_dir, METRICS_DIRNAME="")


@pytest.mark.parametrize("field", ["filename", "data_filename"])
@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "a\\b", "C:x", "a*b", "x.", " x", None])
def test_a_dashboard_file_name_that_is_not_plain_is_refused(run_dir, field, bad):
    with pytest.raises(ValueError, match=rf"DashboardConfig\.{field} must be a plain"):
        build(run_dir, dashboard=quiet(**{field: bad}))
    assert not run_dir.exists()


@pytest.mark.parametrize("bad", ["", "a/b"])
def test_a_dashboard_name_is_checked_even_when_the_dashboard_is_off(run_dir, bad):
    # The config is the one the trainer would use; it need not be switched on to be wrong.
    config = quiet(filename=bad)
    with pytest.raises(ValueError, match=r"DashboardConfig\.filename"):
        build(run_dir, dashboard=config)


def test_a_non_string_is_refused_not_crashed_on(run_dir):
    with pytest.raises(ValueError, match="must be a plain"):
        build(run_dir, LOG_FILENAME=3)


RUN_DIR_ENTRIES = [
    ("CHECKPOINTS_DIRNAME", "METRICS_DIRNAME"),
    ("CHECKPOINTS_DIRNAME", "PLOTS_DIRNAME"),
    ("METRICS_DIRNAME", "PLOTS_DIRNAME"),
    ("LOG_FILENAME", "CONFIG_FILENAME"),
    ("PLOTS_DIRNAME", "LOG_FILENAME"),
    ("METRICS_DIRNAME", "CONFIG_FILENAME"),
]


@pytest.mark.parametrize(("first", "second"), RUN_DIR_ENTRIES)
def test_two_entries_of_run_dir_may_not_share_a_name(run_dir, first, second):
    with pytest.raises(ValueError, match=r"name the same entry \('same'\); they must differ"):
        build(run_dir, **{first: "same", second: "same"})
    assert not run_dir.exists()


def test_the_message_names_both_constants(run_dir):
    expected = r"Sub\.PLOTS_DIRNAME and Sub\.METRICS_DIRNAME name the same entry \('plots'\)"
    with pytest.raises(ValueError, match=expected):
        build(run_dir, METRICS_DIRNAME="plots")


def test_names_are_compared_without_regard_to_case(run_dir):
    with pytest.raises(ValueError, match="name the same entry"):
        build(run_dir, METRICS_DIRNAME="Plots")


def test_the_dashboard_files_share_run_dir_with_the_rest(run_dir):
    with pytest.raises(ValueError, match=r"DashboardConfig\.filename and Sub\.LOG_FILENAME"):
        build(run_dir, LOG_FILENAME="Dashboard.HTML", dashboard=quiet())
    with pytest.raises(ValueError, match=r"DashboardConfig\.data_filename"):
        build(run_dir, dashboard=quiet(data_filename="metrics"))
    with pytest.raises(ValueError, match="name the same entry"):
        build(run_dir, dashboard=quiet(filename="d.html", data_filename="D.HTML"))


@pytest.mark.parametrize("stems", [
    ("LATEST_CHECKPOINT_STEM", "BEST_CHECKPOINT_STEM"),
    ("EPOCH_METRICS_STEM", "STEP_METRICS_STEM"),
])
def test_two_stems_in_one_directory_may_not_share_a_name(run_dir, stems):
    with pytest.raises(ValueError, match="name the same entry"):
        build(run_dir, **{stems[0]: "x", stems[1]: "X"})
    assert not run_dir.exists()


def test_a_name_may_repeat_across_directories(run_dir):
    trainer = build(run_dir, BEST_CHECKPOINT_STEM="metrics", STEP_METRICS_STEM="plots")
    assert trainer.get_best_checkpoint_path().name == "metrics.pth"
    build(run_dir.parent / "other", LATEST_CHECKPOINT_STEM="latest", EPOCH_METRICS_STEM="latest")


def test_the_defaults_pass(run_dir):
    trainer = build(run_dir, dashboard=quiet())
    assert trainer.run_dir == run_dir


@pytest.mark.parametrize("constants", [
    {"CHECKPOINTS_DIRNAME": "ckpt"},
    {"LOG_FILENAME": "train.log"},
    {"PLOTS_DIRNAME": ".hidden"},
    {"METRICS_DIRNAME": "指標", "CONFIG_FILENAME": "設定.json"},
    {"LATEST_CHECKPOINT_STEM": "last", "BEST_CHECKPOINT_STEM": "top"},
    {"PLOTS_DIRNAME": "a b", "METRICS_DIRNAME": "a.b", "LOG_FILENAME": "-_()[]"},
])
def test_a_reasonable_override_passes(run_dir, constants):
    build(run_dir, **constants)


def test_an_override_takes_effect_in_the_run(run_dir):
    trainer = build(run_dir, CHECKPOINTS_DIRNAME="ckpt")
    assert trainer.get_latest_checkpoint_path().parent == run_dir / "ckpt"


@pytest.mark.parametrize("value", ["", ".", "..", "a/b", "a\\b", "C:", "<", "\x07", " a", "plots."])
def test_is_plain_name_rejects(value):
    assert BaseTrainer._is_plain_name(value) is False


@pytest.mark.parametrize("value", ["plots", ".hidden", "a.b", "log.txt", "a b", "指標", "..a", "a..b"])
def test_is_plain_name_accepts(value):
    assert BaseTrainer._is_plain_name(value) is True


def test_is_plain_name_refuses_what_is_not_a_string():
    assert BaseTrainer._is_plain_name(None) is False
    assert BaseTrainer._is_plain_name(5) is False


def test_two_spellings_of_one_accented_name_are_the_same_entry(tmp_path):
    # A filesystem that normalizes names reads the composed and the decomposed
    # spelling of an accented letter as one entry, so the check does too.
    composed, decomposed = "café", "café"
    assert composed != decomposed

    class Sub(TinyTrainer):
        METRICS_DIRNAME = composed
        PLOTS_DIRNAME = decomposed

    with pytest.raises(ValueError, match="name the same entry"):
        Sub(num_epochs=1, run_dir=tmp_path / "run")
    assert not (tmp_path / "run").exists()
