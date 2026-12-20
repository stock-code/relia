"""Bad input to a core command ends with one plain line and exit 2, never a Python traceback;
and the demo report shows no raw markdown. Each case was hit on a first run (relia #43)."""

import json

from relia import cli
from relia.cli import main


def _run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out + out.err


def test_an_inspect_ai_log_that_is_not_from_inspect_robots_is_refused_plainly(tmp_path, capsys):
    log = tmp_path / "log.json"
    log.write_text(json.dumps({"eval": {"task": "x"}, "samples": [{"id": 1, "scores": {}}]}))
    code, out = _run(capsys, "import", str(log), "--name", "a", "--out", str(tmp_path / "o"))
    assert code == 2 and "Traceback" not in out and "crashed" not in out
    assert "inspect-robots" in out and "epochs" in out


def test_an_inspect_robots_log_with_no_trials_says_so(tmp_path, capsys):
    log = tmp_path / "log.json"
    log.write_text(json.dumps({"eval": {"task": "x"}, "samples": []}))
    code, out = _run(capsys, "import", str(log), "--name", "a", "--out", str(tmp_path / "o"))
    assert code == 2 and "no trials" in out and "scorer None" not in out


def test_a_per_task_entry_without_metrics_is_refused_plainly(tmp_path, capsys):
    d = tmp_path / "ev"
    d.mkdir()
    (d / "eval_info.json").write_text(json.dumps({"per_task": [{"task_group": "g", "task_id": 0}]}))
    code, out = _run(capsys, "import", str(d), "--name", "a", "--out", str(tmp_path / "o"),
                     "--policy", "p", "--env", "pusht")  # fmt: skip
    assert code == 2 and "crashed" not in out
    assert "metrics" in out and "g 0" in out


def test_a_missing_import_path_is_named_before_any_flag_advice(tmp_path, capsys):
    missing = tmp_path / "nope"
    code, out = _run(capsys, "import", str(missing), "--name", "a", "--out", str(tmp_path / "o"))
    assert code == 2 and str(missing) in out and "not found" in out
    assert "--policy" not in out


def test_a_bad_camera_spec_on_check_robot_is_refused_plainly(capsys):
    for spec in ["badspec", "front=0:big", "=0"]:
        code, out = _run(capsys, "check-robot", "--policy", "x", "--camera", spec)
        assert code == 2 and "crashed" not in out, spec
        assert "NAME=INDEX" in out, spec


def test_check_view_capture_takes_a_device_path_like_guard(monkeypatch):
    # argparse refused anything but a number; guard and the camera code take paths and files
    seen = []
    monkeypatch.setattr(cli, "cmd_check_view", lambda args: seen.append(args.capture) or 0)
    for source in ["/dev/video0", "1"]:
        assert main(["check-view", "local/ds", "--capture", source]) == 0
    assert seen == ["/dev/video0", "1"]


def test_the_demo_report_shows_commands_as_code_not_backticks(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    capsys.readouterr()
    page = next(tmp_path.glob("*.html")).read_text()
    assert "`" not in page.split("<script")[0]
    assert "<code>relia demo</code>" in page
