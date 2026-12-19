"""relia's offline pages share the site's light look and load nothing from the network."""

import re

from relia.core import report, review, ui


def _all_css():
    return ui.CSS + report.CSS + review.CSS


def test_light_tokens_and_no_old_blue():
    css = ui.CSS
    for token in (
        "--bg:#f4f3ef",
        "--card:#ffffff",
        "--fg:#111111",
        "--acc:#111111",
        "--new:#0f7b3e",
        "--gone:#c62828",
        "--warn:#a16207",
    ):
        assert token in css, token
    assert "#2f5bb7" not in _all_css().lower()


def test_no_dark_flip():
    assert "prefers-color-scheme" not in _all_css()
    assert "#161513" not in _all_css()


def test_unsettled_verdict_uses_the_warning_colour():
    assert re.search(r"\.unsure\{[^}]*color:var\(--warn\)", report.CSS)


def test_pages_load_nothing_external():
    out = ui.page("t", "<p>x</p>")
    for bad in ("http://", "https://", "<link", "@import"):
        assert bad not in out and bad not in _all_css(), bad


def test_failure_ramp_runs_from_light_grey_to_ink():
    # with an ink accent, a ramp ending at --mut (a dark text grey) gives five near-identical greys
    task = "AlohaTransferCube-v0"
    colors = report._label_colors(task, report.task_labels(task))
    assert colors and all("var(--ramp)" in c for c in colors.values() if c.startswith("color-mix"))
    assert "--ramp:#b0aea7" in ui.CSS


def test_held_curve_is_quieter_than_a_breaking_one():
    # a curve with no break is drawn in the light ramp grey, not a dark grey close to ink
    assert ".curve.held .line{stroke:var(--ramp)}" in report.CSS
