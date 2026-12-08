"""The dashboard engine — the one public component nothing else would notice breaking.

`Dashboard` is exported, documented, and driven by every `dashboard=True` run, yet the
trainer only ever reaches it through `_dash_*` wrappers that treat a dead dashboard as a
no-op. So a renamed payload key, a placeholder left unsubstituted in the HTML shell, or a
step window that never resets would all reach a user's browser before they reached a test.

Every dashboard here is hermetic: no HTTP server, no browser.
"""

import json
import re
from dataclasses import replace
from datetime import datetime, timedelta

import pytest
from conftest import TinyTrainer, make_loader

from train4all import Phase
from train4all._dashboard import Dashboard, DashboardConfig, PhaseSpec
from train4all._dashboard.engine import _CSS, _HTML_SHELL

SCHEDULE = [
    PhaseSpec("train", training=True, steps=10),
    PhaseSpec("val", steps=4),
]


@pytest.fixture
def config():
    """Never open a browser, never bind a port — the suite must stay hermetic."""
    return DashboardConfig(open_browser=False, serve=False)


@pytest.fixture
def dash(config, tmp_path):
    return Dashboard(config, tmp_path)


def payload(tmp_path, config) -> dict:
    """The JSON the browser polls, parsed as a browser would parse it."""
    text = (tmp_path / config.data_filename).read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject)


def _reject(token: str):
    """`json.loads` accepts NaN / Infinity by default; `JSON.parse` does not."""
    raise AssertionError(f"payload is not valid JSON — a browser would reject {token!r}")


# ── Lifecycle ─────────────────────────────────────────────────────────────────


def test_initialize_writes_the_shell_and_the_first_snapshot(dash, config, tmp_path):
    dash.initialize({"num_epochs": 3})

    assert (tmp_path / config.filename).exists()
    assert (tmp_path / config.data_filename).exists()
    assert payload(tmp_path, config)["status"] == "training"


def test_the_shell_carries_the_config_not_the_placeholders(dash, config, tmp_path):
    """Every `__T4A_*` token must be substituted; one survivor is a dead dashboard."""
    dash.initialize({})
    html = (tmp_path / config.filename).read_text(encoding="utf-8")

    assert "__T4A_" not in html, "a placeholder survived the substitution"
    assert f'content="{config.poll_interval_ms}"' in html
    assert f'content="{config.data_filename}"' in html
    assert f'content="{config.stale_after_ms}"' in html


def test_active_is_true_only_between_initialize_and_finalize(dash):
    assert not dash.active
    dash.initialize({})
    assert dash.active
    dash.finalize(3, 3)
    assert not dash.active


def test_finalize_embeds_the_data_so_the_page_survives_the_process(dash, config, tmp_path):
    """The point of inlining: the run ends, the server dies, the file still renders."""
    dash.initialize({})
    dash.finalize(3, 3, {"loss": {"train": [0.5, 0.4, 0.3]}}, 0.3, 3)

    html = (tmp_path / config.filename).read_text(encoding="utf-8")
    _, _, tail = html.partition("window.__TRAIN4ALL_DATA__=")
    assert tail, "the final data was never inlined into the shell"

    embedded = json.loads(tail.partition(";</script>")[0], parse_constant=_reject)
    assert embedded["status"] == "completed"
    assert embedded["epoch_metrics"]["loss"]["train"] == [0.5, 0.4, 0.3]


def test_a_run_that_fails_says_so_and_says_why(dash, config, tmp_path):
    """A run that dies with an exception must not go quiet and be declared *Offline*
    half a minute later: it had the chance to say what happened, so it says it."""
    dash.initialize({}, phases=SCHEDULE)
    dash.update(2, 5, {"loss": {"train": [0.9]}}, 0.9, 1, step=7, num_steps=10,
                step_metrics={"loss": 0.8}, phase_name="train")
    dash.finalize(2, 5, {"loss": {"train": [0.9]}}, 0.9, 1, error=RuntimeError("CUDA out of memory"))
    d = payload(tmp_path, config)

    assert d["status"] == "failed"
    assert d["error"] == "RuntimeError: CUDA out of memory"
    assert (d["current_step"], d["num_steps"], d["last_phase"]) == (7, 10, "train"), \
        "a run cut short is shown where it stopped, not at the end of a phase it never finished"
    assert not dash.active


def test_ctrl_c_is_recorded_as_an_interruption(dash, config, tmp_path):
    dash.initialize({}, phases=SCHEDULE)
    dash.finalize(1, 5, error=KeyboardInterrupt())
    d = payload(tmp_path, config)

    assert d["status"] == "interrupted"
    assert d["error"] == "KeyboardInterrupt", "an exception with no message is named, with no dangling colon"


def test_a_completed_run_carries_no_error(dash, config, tmp_path):
    dash.initialize({})
    dash.finalize(3, 3)

    assert payload(tmp_path, config)["error"] is None


def test_the_failure_is_embedded_so_the_page_still_says_it_after_the_process_is_gone(dash, config, tmp_path):
    dash.initialize({})
    dash.finalize(1, 3, error=ValueError("bad batch"))

    html = (tmp_path / config.filename).read_text(encoding="utf-8")
    _, _, tail = html.partition("window.__TRAIN4ALL_DATA__=")
    embedded = json.loads(tail.partition(";</script>")[0], parse_constant=_reject)
    assert (embedded["status"], embedded["error"]) == ("failed", "ValueError: bad batch")


def test_text_from_the_run_cannot_close_the_embedded_script(dash, config, tmp_path):
    """The final data is inlined in a `<script>`, where the HTML parser decides where the
    element ends. An error message quoting a web page is enough to carry `</script>` —
    which, unescaped, ends the block early and spills the rest of the JSON onto the page."""
    hostile = "502 Bad Gateway: <html><script>alert(1)</script><!-- x --></html>"
    dash.initialize({"note": hostile})
    dash.finalize(1, 3, error=RuntimeError(hostile))

    html = (tmp_path / config.filename).read_text(encoding="utf-8")
    _, _, tail = html.partition("window.__TRAIN4ALL_DATA__=")
    blob = tail.partition(";</script>\n</head>")[0]
    assert "</script" not in blob and "<!--" not in blob, "the payload can end its own script element"
    assert json.loads(blob, parse_constant=_reject)["error"] == f"RuntimeError: {hostile}", \
        "the escaping must read back as the same text"


def test_a_retry_on_the_same_dashboard_opens_clean(dash, config, tmp_path):
    """A run that failed and is tried again in the same process is a new run: the page
    must not open on the old error, the old position, or a heartbeat that stays stopped."""
    dash.initialize({}, phases=SCHEDULE)
    dash.update(2, 5, step=7, num_steps=10, step_metrics={"loss": 0.8}, phase_name="train",
                learning_rate=0.1, gpu_mem=(1.0, 8.0))
    dash.finalize(2, 5, error=RuntimeError("boom"))

    dash.initialize({}, phases=SCHEDULE)
    d = payload(tmp_path, config)
    assert (d["status"], d["error"], d["step_loss"]) == ("training", None, [])
    assert (d["learning_rate"], d["gpu_mem_used"], d["gpu_mem_total"]) == (None, None, None), (
        "the old run's last readings would stand in the rail before the retry's first step"
    )
    assert not dash._keepalive_stop.is_set(), "the retried run would have no heartbeat"

    dash.finalize(1, 5, error=RuntimeError("again"))
    d = payload(tmp_path, config)
    assert (d["current_step"], d["num_steps"], d["last_phase"]) == (0, 0, ""), (
        "the retry never reported a step, so it has no position to inherit"
    )


def test_a_run_cut_short_keeps_the_step_with_its_own_phases_length(dash, config, tmp_path):
    """A length-less phase after a sized one: its step must not be shown against the
    other phase's length ("step 900 of 620")."""
    dash.initialize({}, phases=SCHEDULE)
    dash.update(1, 5, step=620, num_steps=620, step_metrics={"loss": 0.5}, phase_name="train")
    dash.update(1, 5, step=900, num_steps=0, step_metrics={"loss": 0.5}, phase_name="stream")
    dash.finalize(1, 5, error=RuntimeError("boom"))
    d = payload(tmp_path, config)

    assert (d["current_step"], d["num_steps"], d["last_phase"]) == (900, 0, "stream")


# ── The payload ───────────────────────────────────────────────────────────────


def test_update_publishes_the_live_state(dash, config, tmp_path):
    dash.initialize({}, phases=SCHEDULE, monitor="accuracy", monitor_phase="val")
    dash.update(
        2, 5, {"loss": {"train": [0.9, 0.7]}}, 0.7, 2,
        epochs_no_improve=1, is_gradient_phase=True,
        step=3, num_steps=10, step_metrics={"loss": 0.66},
        phase_name="train", learning_rate=1e-3, gpu_mem=(4.0, 8.0),
    )
    d = payload(tmp_path, config)

    assert (d["current_epoch"], d["num_epochs"]) == (2, 5)
    assert (d["current_step"], d["num_steps"]) == (3, 10)
    assert d["last_phase"] == "train"
    assert d["is_gradient_phase"] is True
    assert d["last_step_metrics"] == {"loss": 0.66}
    assert (d["monitor"], d["monitor_phase"]) == ("accuracy", "val")
    assert (d["best_value"], d["best_epoch"]) == (0.7, 2)
    assert d["epochs_no_improve"] == 1
    assert d["learning_rate"] == 1e-3
    assert (d["gpu_mem_used"], d["gpu_mem_total"]) == (4.0, 8.0)


def test_the_schedule_rides_along_in_the_payload(dash, config, tmp_path):
    """The phase list is the dashboard's whole model of an epoch — it lays out the epoch bar."""
    dash.initialize({}, phases=SCHEDULE)
    dash.update(1, 5)

    assert payload(tmp_path, config)["phases"] == [
        {"name": "train", "training": True, "steps": 10, "every": 1},
        {"name": "val", "training": False, "steps": 4, "every": 1},
    ]


def test_no_best_yet_is_published_as_null_not_a_sentinel(dash, config, tmp_path):
    """`best_epoch is None` is the single source of truth for "no best yet". The ±inf
    sentinel must never leak: it flips sign with monitor_mode, and `Infinity` is not JSON.
    """
    dash.initialize({})
    dash.update(1, 3, {}, float("inf"), None)

    assert payload(tmp_path, config)["best_value"] is None


# ── The step-loss window ──────────────────────────────────────────────────────


def test_the_window_records_true_step_numbers_not_the_sample_count(dash, config, tmp_path):
    """Writes are throttled, so samples are sparse — the axis must still report the real
    step each one happened at, not how many samples have accumulated."""
    dash.initialize({}, phases=SCHEDULE)
    for step in (4, 8, 12):
        dash.update(1, 5, step=step, num_steps=20,
                    step_metrics={"loss": float(step)}, phase_name="train")
    d = payload(tmp_path, config)

    assert d["step_loss"] == [4.0, 8.0, 12.0]
    assert (d["step_loss_first"], d["step_loss_last"]) == (4, 12)
    assert d["step_loss_phase"] == "train"


def test_the_window_resets_when_the_phase_changes(dash, config, tmp_path):
    dash.initialize({}, phases=SCHEDULE)
    dash.update(1, 5, step=1, num_steps=10, step_metrics={"loss": 0.9}, phase_name="train")
    dash.update(1, 5, step=2, num_steps=10, step_metrics={"loss": 0.8}, phase_name="train")
    dash.update(1, 5, step=1, num_steps=4, step_metrics={"loss": 0.5}, phase_name="val")
    d = payload(tmp_path, config)

    assert d["step_loss"] == [0.5], "the training losses leaked into the val graph"
    assert d["step_loss_phase"] == "val"
    assert d["step_loss_first"] == 1


def test_the_window_is_bounded(dash, config, tmp_path):
    """It is a rolling window of recent activity — a long epoch must not grow the payload."""
    dash.initialize({}, phases=SCHEDULE)
    cap = payload(tmp_path, config)["step_loss_cap"]

    for step in range(1, cap + 21):
        dash.update(1, 5, step=step, num_steps=cap + 50,
                    step_metrics={"loss": float(step)}, phase_name="train")
    d = payload(tmp_path, config)

    assert len(d["step_loss"]) == cap, "the rolling window grew without bound"
    assert d["step_loss_last"] == cap + 20
    assert d["step_loss_first"] == 21, "the oldest samples did not roll off"


def test_a_nonfinite_metric_never_reaches_the_browser(dash, config, tmp_path):
    """`JSON.parse` rejects NaN and Infinity, so one divergent metric would blank the whole
    dashboard rather than just its own readout — and `compute_metrics` can return NaN (a
    0/0 rate, an empty-class F1) while the loss itself stays perfectly finite.
    """
    dash.initialize({}, phases=SCHEDULE)
    dash.update(
        1, 5, {"f1": {"train": [float("nan")]}},
        step=1, num_steps=10, phase_name="train",
        step_metrics={"loss": 0.5, "f1": float("nan")},
    )
    d = payload(tmp_path, config)   # raises if the browser could not parse it

    assert d["last_step_metrics"] == {"loss": 0.5, "f1": None}
    assert d["epoch_metrics"]["f1"]["train"] == [None]
    assert d["step_loss"] == [0.5], "one divergent metric blanked the finite loss too"


def test_a_nonfinite_loss_never_enters_the_step_window(dash, config, tmp_path):
    """The window is auto-scaled, so one NaN or Infinity would collapse the whole trace —
    and unlike the payload's other numbers it cannot be published as `null` instead: this
    is a list of points to draw, not a readout with an absent state.
    """
    dash.initialize({}, phases=SCHEDULE)
    for step, loss in enumerate([0.9, float("nan"), float("inf"), -float("inf"), 0.7], 1):
        dash.update(1, 5, step=step, num_steps=10,
                    step_metrics={"loss": loss}, phase_name="train")
    d = payload(tmp_path, config)

    assert d["step_loss"] == [0.9, 0.7], "a non-finite loss entered the window"
    assert d["step_loss_last"] == 5, "the surviving samples kept their true step numbers"


# ── Heartbeat ─────────────────────────────────────────────────────────────────


def test_heartbeat_refreshes_liveness_without_changing_the_data(dash, config, tmp_path):
    """It exists so a long synchronous pause (a big save, heavy plotting) does not read as
    *Offline* — it must move the clock and nothing else."""
    dash.initialize({}, phases=SCHEDULE)
    dash.update(2, 5, {"loss": {"train": [0.9, 0.7]}}, 0.7, 2, step=3, num_steps=10,
                phase_name="train", step_metrics={"loss": 0.66})
    before = payload(tmp_path, config)

    dash.heartbeat()
    after = payload(tmp_path, config)

    assert after["last_update_ms"] >= before["last_update_ms"]
    assert {k: v for k, v in after.items() if k not in ("last_update_ms", "updated_at")} == \
           {k: v for k, v in before.items() if k not in ("last_update_ms", "updated_at")}


def test_heartbeat_is_a_no_op_outside_the_run(dash, config, tmp_path):
    dash.heartbeat()                                     # before initialize — nothing to beat
    assert not (tmp_path / config.data_filename).exists()

    dash.initialize({})
    dash.finalize(3, 3)
    done = payload(tmp_path, config)

    dash.heartbeat()                                     # after finalize — the run is over
    assert payload(tmp_path, config)["last_update_ms"] == done["last_update_ms"]


# ── Reporting ─────────────────────────────────────────────────────────────────


def test_url_falls_back_to_a_file_uri_without_a_server(dash, config, tmp_path):
    dash.initialize({})
    assert dash.url == dash.path.as_uri()
    assert dash.path == (tmp_path / config.filename).resolve()


def test_poll_s_is_the_interval_in_seconds(config, tmp_path):
    assert Dashboard(replace(config, poll_interval_ms=250), tmp_path).poll_s == 0.25


def test_elapsed_runs_from_mark_started(dash):
    assert dash.elapsed is None, "nothing has started yet"
    dash.mark_started()
    assert dash.elapsed is not None
    assert dash.elapsed.total_seconds() >= 0


def test_elapsed_does_not_follow_the_wall_clock(dash, monkeypatch):
    # A start in the past is carried over once; after that the interval is measured
    # on the monotonic clock, so moving the wall clock does not move it.
    import train4all._dashboard.engine as engine

    dash.mark_started(datetime.now() - timedelta(minutes=5))
    assert 299 < dash.elapsed.total_seconds() < 310

    class AnHourLater(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(hours=1)

    monkeypatch.setattr(engine, "datetime", AnHourLater)
    assert 299 < dash.elapsed.total_seconds() < 310


# ── The Python ↔ JavaScript seam ──────────────────────────────────────────────
# The browser half of the dashboard is ~1,200 lines of CSS and JavaScript in `style.css`
# and `shell.html`, so no Python test executes it and coverage cannot even see it. What
# actually rots across that seam is not the algorithm — it is the *names*: rename a
# payload key on the Python side, or an element id in the shell, and the script silently
# reads `undefined` forever. The page does not crash; it just goes blank. These tests are
# the name chain, checked statically — no browser required.

def test_every_payload_key_the_script_reads_is_one_the_dashboard_writes(dash, config, tmp_path):
    dash.initialize({}, phases=SCHEDULE)
    written = set(payload(tmp_path, config))

    read = set(re.findall(r"\bd\.([a-z_][a-z0-9_]*)", _HTML_SHELL))
    orphans = sorted(read - written)
    assert not orphans, f"the script reads payload keys nothing writes: {orphans}"


def test_the_payload_carries_nothing_the_script_never_reads(dash, config, tmp_path):
    """The other direction: a key no one reads is weight the browser downloads every tick."""
    dash.initialize({}, phases=SCHEDULE)
    written = set(payload(tmp_path, config))

    read = set(re.findall(r"\bd\.([a-z_][a-z0-9_]*)", _HTML_SHELL))
    assert not sorted(written - read), "the payload carries keys the script never reads"


def test_every_element_the_script_drives_exists_in_the_shell():
    driven = set(re.findall(r"(?:el|setText|renderKV)\(\s*'([a-z0-9_-]+)'", _HTML_SHELL))
    present = set(re.findall(r'id="([a-z0-9_-]+)"', _HTML_SHELL))

    missing = sorted(driven - present)
    assert not missing, f"the script drives elements the shell does not define: {missing}"


# ── The stylesheet ↔ script seam ──────────────────────────────────────────────
# One layer below the names above, and the same rot. A custom property the script asks
# for by name and the stylesheet does not define resolves to the empty string: the
# element renders unstyled rather than wrong, which is what a screenshot review misses.
# A CSS linter would pass every case here — each is valid CSS that simply meets nothing
# on the other side — so the seam, not the syntax, is what is worth checking.

TOKEN_DEFINITION = re.compile(r"(--[a-z0-9-]+)\s*:")

# `setAccent` composes its ink name at runtime — `'var(--st-' + mode + ')'` — so the
# literal the regexes below see is this stem rather than any real token. The status
# test is what covers that family.
COMPOSED_STEM = "--st-"


def theme_tokens(selector: str) -> set[str]:
    """The custom properties one theme's block declares."""
    block = re.search(rf"{re.escape(selector)}\s*\{{(.*?)\n\}}", _CSS, re.S)
    assert block, f"the stylesheet has no {selector} block"
    return set(TOKEN_DEFINITION.findall(block.group(1)))


def tokens_named() -> set[str]:
    """Every custom property the page names — a CSS `var()`, or a quoted token in the
    script, which is the only reason a `--name` string ever appears in JavaScript."""
    blob = _CSS + _HTML_SHELL
    named = set(re.findall(r"var\(\s*(--[a-z0-9-]+)", blob))
    named |= set(re.findall(r"""['"](--[a-z0-9-]+)['"]""", _HTML_SHELL))
    return named - {COMPOSED_STEM}


def test_both_themes_declare_the_same_tokens():
    """A token one theme declares and the other omits keeps the first theme's value —
    a night-mode ink left on a daylight panel, with nothing in the CSS to say so."""
    dark = theme_tokens(':root, [data-theme="dark"]')
    light = theme_tokens('[data-theme="light"]')

    assert dark == light, f"the two themes disagree on: {sorted(dark ^ light)}"


def test_every_token_the_page_reads_is_one_the_stylesheet_declares():
    declared = set(TOKEN_DEFINITION.findall(_CSS + _HTML_SHELL))

    orphans = sorted(tokens_named() - declared)
    assert not orphans, f"the page reads tokens the stylesheet never declares: {orphans}"


def test_the_stylesheet_declares_nothing_the_page_never_reads():
    """The other direction: a dead token is a colour decision no one can see applied."""
    declared = set(TOKEN_DEFINITION.findall(_CSS + _HTML_SHELL))
    status_inks = {t for t in declared if t.startswith(COMPOSED_STEM)}

    unread = sorted(declared - tokens_named() - status_inks)
    assert not unread, f"the stylesheet declares tokens nothing reads: {unread}"


def test_every_class_the_stylesheet_styles_is_one_the_shell_can_wear():
    """A selector nothing can match is not dead weight — it is a style that silently does
    not apply. `.g-bezel line` was once exactly that: tick marks hung under an element carrying
    `id="g-bezel"` and no class, so they drew and never painted.
    Only this direction is checked; a class the shell wears may be styled by an id or an
    element rule, so the reverse would flag what is merely a query handle.
    """
    selectors = re.sub(r"/\*.*?\*/", "", _CSS, flags=re.S)      # prose names files: .py, .html
    styled = set(re.findall(r"\.([a-zA-Z][\w-]*)", re.sub(r"\{[^{}]*\}", "", selectors)))

    worn = set()
    for value in re.findall(r'class\s*=\s*\\?["\']([^"\'\\]*)', _HTML_SHELL):
        worn |= set(value.split())
    for line in _HTML_SHELL.splitlines():
        if "className" in line or "classList" in line:
            worn |= {t for lit in re.findall(r'["\']([^"\']*)["\']', line) for t in lit.split()}

    unmatched = sorted(styled - worn)
    assert not unmatched, f"the stylesheet styles classes the shell never wears: {unmatched}"


def test_every_status_a_run_can_rest_in_has_an_ink_in_both_themes():
    """`setAccent` builds `--st-<mode>` from the mode the page is in, unless the run is
    moving — then the status wears the running phase's ink. A resting mode with no matching
    token blanks the accent colour: the status dot, the run bar and the favicon lose their
    ink. A token for a moving mode is the reverse fault, a colour nothing can show."""
    labels = re.search(r"MODE_LABEL = \{(.*?)\};", _HTML_SHELL, re.S)
    assert labels, "the script no longer declares MODE_LABEL"
    modes = set(re.findall(r"(\w+):\s*'", labels.group(1)))
    assert modes, "MODE_LABEL parsed as empty"

    live = re.search(r"const isLive = \(mode\) => (.*?);", _HTML_SHELL)
    assert live, "the script no longer declares isLive"
    moving = set(re.findall(r"'(\w+)'", live.group(1)))
    assert moving and moving < modes, f"isLive names modes MODE_LABEL does not: {sorted(moving - modes)}"

    for theme in (':root, [data-theme="dark"]', '[data-theme="light"]'):
        inks = {t.removeprefix(COMPOSED_STEM) for t in theme_tokens(theme) if t.startswith(COMPOSED_STEM)}
        resting = modes - moving
        assert resting == inks, f"{theme} and the resting modes disagree on: {sorted(resting ^ inks)}"


# ── Who owns the page ─────────────────────────────────────────────────────────


def test_a_custom_loop_gets_no_dashboard_page(run_dir, config):
    # The page belongs to train(): a loop built from prepare_run() and epoch_iterator()
    # neither opens nor writes it, however the trainer was configured.
    trainer = TinyTrainer(
        num_epochs=2, learning_rate=0.1, run_dir=run_dir, progress_bar=False, dashboard=config,
    )
    trainer.prepare_run()
    train = Phase("train", make_loader(8), training=True)
    for _epoch, _num_epochs in trainer.epoch_iterator():
        trainer.execute_phase(train)
        trainer.finalize_epoch(None)
        trainer.save_artifacts()

    assert trainer.get_latest_checkpoint_path().exists()
    assert not (run_dir / config.filename).exists()
    assert not (run_dir / config.data_filename).exists()
