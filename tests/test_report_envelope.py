"""Reports show what race-real --demos measured: commands past the demos' range, and the view."""

from pathlib import Path

from test_report import ep

from relia.core import store
from relia.core.report import markdown_card, write_report

DEMOS = {"envelope_demos": {"act": "demos/one", "act2": "demos/two"}}


def _run(tmp_path: Path, name: str, past: list, setup: dict) -> Path:
    eps = []
    for i, p in enumerate(past):
        e = ep(name, 1000 + i)
        e.setup = {"relia": "abc1234", "device": "mps", "batch": 1} | setup
        if p is not None:
            e.params = {"envelope": {
                "wrist_roll.pos": {"past": p, "steps": 3, "of": 300},
                "elbow_flex.pos": {"past": 5.5, "steps": 1, "of": 300},
            }}  # fmt: skip
        eps.append(e)
    f = tmp_path / name / "episodes.jsonl"
    store.append(f, eps)
    return f


def test_the_card_shows_how_often_commands_left_the_demos_range(tmp_path):
    f = _run(tmp_path, "act", [6.9, 6.1] * 6 + [None] * 18, DEMOS)  # 12 of 30
    md = markdown_card([f])
    assert "act: 12/30 (40%, 25–58%) episodes sent a command past the training demos' range; " \
        "furthest: wrist_roll.pos 6.9 past it (demos' units)" in md  # fmt: skip
    page = write_report([f], tmp_path / "r.html").read_text()
    assert "Left the demos' range" in page and "12/30 · 40% · 25–58" in page


def test_a_clean_checked_run_says_zero_and_an_unchecked_run_says_nothing(tmp_path):
    clean = _run(tmp_path, "act", [None] * 30, DEMOS)
    assert "act: 0/30 (0%, 0–11%) episodes sent a command past" in markdown_card([clean])
    plain = _run(tmp_path, "plain", [None] * 30, {})
    md = markdown_card([plain])
    assert "past the training demos' range" not in md
    assert "Left the demos' range" not in write_report([plain], tmp_path / "p.html").read_text()


def test_rows_from_before_the_demos_were_recorded_count_as_checked_when_any_left(tmp_path):
    f = _run(tmp_path, "act", [7.0] + [None] * 9, {})
    assert "act: 1/10 (10%, 2–40%) episodes sent a command past" in markdown_card([f])


def test_a_non_finite_command_is_named_as_such(tmp_path):
    f = _run(tmp_path, "act", [float("inf")] + [None] * 9, DEMOS)
    assert "furthest: wrist_roll.pos a non-finite command" in markdown_card([f])


def test_the_view_and_any_forced_warning_are_shown(tmp_path):
    view = {"front": {"dx": 0.041, "dy": -0.002, "degrees": 0.4, "scale": 1.0, "light": 0.97,
                      "warnings": ["camera moved 4.1% of the width (more than 3%)"]},
            "wrist": {"dx": 0.0, "dy": 0.0, "degrees": 0.1, "scale": 1.0, "light": 1.02,
                      "warnings": []}}  # fmt: skip
    f = _run(tmp_path, "act", [None] * 4, {"view": view})
    page = write_report([f], tmp_path / "r.html").read_text()
    assert "Camera view against training" in page
    assert "front (act)</span><span>moved +4.1% of the width, -0.2% of the height" in page
    assert "Warning passed with --force: camera moved 4.1% of the width" in page
    assert "wrist (act)</span><span>moved +0.0% of the width" in page
    md = markdown_card([f])
    assert "Camera view (act), front: warning passed with --force: camera moved 4.1%" in md
    both = _run(tmp_path, "act2", [None] * 4, {"view": view})
    md = markdown_card([f, both])  # one race session: shown once for both sides
    assert md.count("Camera view (act, act2), front: moved") == 1


def test_runs_without_either_render_as_before(tmp_path):
    f = _run(tmp_path, "act", [None] * 4, {})
    assert "Camera view" not in markdown_card([f])
    assert "Camera view" not in write_report([f], tmp_path / "r.html").read_text()


def test_rows_from_a_session_without_demos_are_not_counted(tmp_path):
    f = _run(tmp_path, "act", [None] * 10, {})  # first session without --demos
    _run(tmp_path, "act", [7.0] * 5 + [None] * 5, DEMOS)  # resumed with --demos
    assert "act: 5/10 (50%, 24–76%) episodes sent a command past" in markdown_card([f])


def test_every_session_s_forced_warning_is_shown(tmp_path):
    def view(dx, warn):
        return {"front": {"dx": dx, "dy": 0.0, "degrees": 0.0, "scale": 1.0, "light": 1.0,
                          "warnings": [warn] if warn else []}}  # fmt: skip

    f = _run(tmp_path, "act", [None] * 2, {"view": view(0.041, "camera moved 4.1%")})
    _run(tmp_path, "act", [None] * 2, {"view": view(0.01, None)})  # a later, clean session
    md = markdown_card([f])
    assert "warning passed with --force: camera moved 4.1%" in md
    assert "moved +1.0% of the width" in md
