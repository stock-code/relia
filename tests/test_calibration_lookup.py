"""Tester: --calibration takes a file, `auto`, or a lerobot robot id (`follower`,
`so_follower/follower`), found where lerobot keeps calibrations:
$HF_LEROBOT_CALIBRATION, else $HF_LEROBOT_HOME/calibration, else $HF_HOME/lerobot/calibration,
else ~/.cache/huggingface/lerobot/calibration, under robots/<robot type>/<id>.json."""

import json
import sys

import pytest
from test_calibration import _cal

from relia.checks.calibration import calibration_root, resolve_calibration
from relia.cli import main

ENV = ("HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME")


@pytest.fixture
def cal_home(tmp_path, monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "cal"))
    return tmp_path / "cal" / "robots"


def _put(root, robot_type, robot_id):
    p = root / robot_type / f"{robot_id}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_cal()))
    return p


def test_root_follows_lerobots_environment(tmp_path, monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert calibration_root() == tmp_path / ".cache" / "huggingface" / "lerobot" / "calibration"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert calibration_root() == tmp_path / "hf" / "lerobot" / "calibration"
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "lr"))
    assert calibration_root() == tmp_path / "lr" / "calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "c"))
    assert calibration_root() == tmp_path / "c"


def test_a_file_path_is_used_as_given(tmp_path, cal_home):
    f = tmp_path / "mine.json"
    f.write_text("{}")
    assert resolve_calibration(str(f)) == f


def test_auto_with_one_calibration(cal_home):
    p = _put(cal_home, "so_follower", "follower")
    assert resolve_calibration("auto") == p


def test_auto_with_none_or_several_is_refused_with_the_choices(cal_home):
    with pytest.raises(ValueError, match="no lerobot calibration"):
        resolve_calibration("auto")
    _put(cal_home, "so_follower", "follower")
    _put(cal_home, "so_follower", "spare")
    with pytest.raises(ValueError, match="so_follower/follower, so_follower/spare"):
        resolve_calibration("auto")


def test_an_id_or_type_and_id(cal_home):
    p = _put(cal_home, "so_follower", "follower")
    q = _put(cal_home, "koch_follower", "follower")
    assert resolve_calibration("so_follower/follower") == p
    assert resolve_calibration("koch_follower/follower") == q
    with pytest.raises(ValueError, match="koch_follower/follower, so_follower/follower"):
        resolve_calibration("follower")  # two robot types share the id
    r = _put(cal_home, "so_follower", "left")
    assert resolve_calibration("left") == r


def test_an_unknown_name_lists_what_exists(cal_home):
    _put(cal_home, "so_follower", "follower")
    with pytest.raises(
        ValueError, match=r"no file or lerobot calibration 'arm2'.*so_follower/follower"
    ):
        resolve_calibration("arm2")


def test_check_calibration_auto(cal_home, capsys):
    _put(cal_home, "so_follower", "follower")
    assert main(["check-calibration", "auto"]) == 0
    assert "so_follower/follower.json" in capsys.readouterr().err


def test_check_calibration_unknown_name_exits_2(cal_home, capsys):
    assert main(["check-calibration", "nope"]) == 2


def test_guard_with_a_robot_id(cal_home, tmp_path):
    _put(cal_home, "so_follower", "follower")
    mark = tmp_path / "ran"
    py = f"import pathlib; pathlib.Path({str(mark)!r}).write_text('x')"
    assert main(["guard", "--calibration", "follower", "--", sys.executable, "-c", py]) == 0
    assert mark.exists()


def test_guard_ambiguous_auto_is_json_exit_2(cal_home, capsys):
    _put(cal_home, "so_follower", "a")
    _put(cal_home, "so_follower", "b")
    assert main(["guard", "--calibration", "auto", "--json", "--", "true"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert "so_follower/a, so_follower/b" in json.dumps(out)


def test_save_ref_resolves_the_name(cal_home, tmp_path):
    _put(cal_home, "so_follower", "follower")
    snap = tmp_path / "snap"
    assert main(["guard", "--save-ref", str(snap), "--calibration", "auto"]) == 0
    assert (snap / "calibration.json").exists()


def test_a_missing_json_path_is_refused_not_looked_up(cal_home, tmp_path):
    _put(cal_home, "so_follower", "follower")
    for value in ("follower.json", str(tmp_path / "elsewhere" / "follower.json"), "a/b/follower"):
        with pytest.raises(ValueError, match="no such calibration file"):
            resolve_calibration(value)
