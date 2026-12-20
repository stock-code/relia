"""Tester: check-demos --camera all checks every camera of a dataset in one run (lerobot
stubbed). Look-alikes come from each camera's first frames, so a joint's share can differ by
camera (on a public SO-101 set: wrist_roll 7/75 on one camera, 12/75 on another)."""

import dataclasses
import json

from test_check_demos_cli import FakeDS, install

import relia.checks.demos as demos
from relia.cli import main


def _two_cams(monkeypatch, flag=None):
    """A wrist + scene dataset; `flag` names a camera whose check reads contradictory."""
    install(monkeypatch, cams=("wrist", "scene"), names=["a.pos", "b.pos"])
    seen = []
    real = demos.check

    def check(ds_demos, names):
        r = real(ds_demos, names)
        cam = ("scene", "wrist")[len(seen) % 2]  # checked in sorted order
        seen.append(cam)
        if cam == flag:
            j = dataclasses.replace(r.joints[0], share=0.4)
            r = dataclasses.replace(r, joints=[j, *r.joints[1:]], contradictory=[j])
        return r

    monkeypatch.setattr(demos, "check", check)
    return seen


def test_camera_all_checks_every_camera_in_one_run(monkeypatch, capsys):
    seen = _two_cams(monkeypatch)
    assert main(["check-demos", "owner/name", "--camera", "all"]) == 0
    out = capsys.readouterr().out
    assert seen == ["scene", "wrist"]
    assert "camera scene" in out and "camera wrist" in out
    assert len(FakeDS.opened) == 1  # the dataset is opened once


def test_camera_all_prints_each_cameras_own_joint_table(monkeypatch, capsys):
    _two_cams(monkeypatch)  # both clean: each camera still shows its own shares
    assert main(["check-demos", "owner/name", "--camera", "all"]) == 0
    out = capsys.readouterr().out
    assert out.count("a.pos") == 2 and out.index("camera wrist") < out.rindex("a.pos")


def test_camera_all_exits_1_when_any_camera_flags(monkeypatch, capsys):
    _two_cams(monkeypatch, flag="scene")
    assert main(["check-demos", "owner/name", "--camera", "all"]) == 1


def test_camera_all_json(monkeypatch, capsys):
    _two_cams(monkeypatch, flag="scene")
    assert main(["check-demos", "owner/name", "--camera", "all", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert [c["camera"] for c in out["cameras"]] == [
        "observation.images.scene", "observation.images.wrist"
    ]  # fmt: skip
    assert out["flagged_cameras"] == ["observation.images.scene"] and out["exit_code"] == 1
    assert all("joints" in c and "n" in c for c in out["cameras"])
    assert "metadata_findings" in out  # checked once for the dataset, not per camera


def test_camera_all_with_compare_is_refused(monkeypatch, capsys):
    _two_cams(monkeypatch)
    assert main(["check-demos", "owner/a", "--camera", "all", "--compare", "owner/b"]) == 2
    assert "--compare" in capsys.readouterr().err


def test_camera_all_with_no_camera_is_bad_input(monkeypatch, capsys):
    install(monkeypatch, cams=(), names=["a.pos", "b.pos"])
    assert main(["check-demos", "owner/name", "--camera", "all"]) == 2
    assert "no cameras" in capsys.readouterr().err


def test_one_camera_output_is_unchanged(monkeypatch, capsys):
    install(monkeypatch, cams=("front",), names=["a.pos", "b.pos"])
    main(["check-demos", "owner/name", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert d["camera"] == "observation.images.front" and "cameras" not in d
