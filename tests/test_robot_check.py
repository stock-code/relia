"""Tester: check-robot catches a policy that would run on inputs it never saw (configs only)."""

from relia.checks.robot_check import check_robot

ACT_SO101 = {  # shape of an ACT checkpoint trained on an SO-101 with two cameras
    "type": "act",
    "input_features": {
        "observation.state": {"shape": [6]},
        "observation.images.front": {"shape": [3, 480, 640]},
        "observation.images.wrist": {"shape": [3, 480, 640]},
    },
    "output_features": {"action": {"shape": [6]}},
}
BOTH = {"front": (640, 480), "wrist": (640, 480)}


def test_the_cameras_it_was_trained_on_pass():
    assert check_robot(ACT_SO101, BOTH) == ([], [])


def test_a_missing_camera_blocks_even_though_lerobot_would_run():
    # lerobot only refuses when neither camera set contains the other; front alone passes there
    blocking, _ = check_robot(ACT_SO101, {"front": (640, 480)})
    assert len(blocking) == 1 and "wrist" in blocking[0].text


def test_cameras_named_differently_block_unless_renamed():
    cams = {"top": (640, 480), "hand": (640, 480)}
    assert check_robot(ACT_SO101, cams)[0]
    rename = {"observation.images.top": "observation.images.front",
              "observation.images.hand": "observation.images.wrist"}  # fmt: skip
    assert check_robot(ACT_SO101, cams, rename=rename) == ([], [])


def test_another_robots_policy_is_blocked_by_its_joint_count():
    aloha = {**ACT_SO101, "input_features": {"observation.state": {"shape": [14]}},
             "output_features": {"action": {"shape": [14]}}}  # fmt: skip
    blocking, _ = check_robot(aloha, {})
    assert [b.issue for b in blocking] == ["state", "action"]


def test_a_size_change_and_an_extra_camera_are_warnings_not_blocks():
    cams = {**BOTH, "side": (1280, 720)}
    cams["front"] = (1280, 720)
    blocking, warnings = check_robot(ACT_SO101, cams)
    assert not blocking
    assert {w.issue for w in warnings} == {"camera", "size"}
    assert any("1280x720" in w.text and "640x480" in w.text for w in warnings)


def test_padded_camera_slots_are_explained_not_flagged():
    cfg = {**ACT_SO101, "empty_cameras": 1}
    pad = {"observation.images.empty_camera_0": {"shape": [3, 480, 640]}}
    cfg["input_features"] = {**ACT_SO101["input_features"], **pad}
    blocking, warnings = check_robot(cfg, BOTH)
    assert not blocking and any("empty_cameras" in w.text for w in warnings)


def test_check_robot_command_exits_1_when_blocked(tmp_path, capsys):
    import json

    from relia.cli import main

    (tmp_path / "config.json").write_text(json.dumps(ACT_SO101))
    assert main(["check-robot", "--policy", str(tmp_path), "--camera", "front=0"]) == 1
    assert "blocked" in capsys.readouterr().out
    args = ["check-robot", "--policy", str(tmp_path), "--camera", "front=0", "--camera", "wrist=1"]
    assert main(args) == 0


def test_a_vla_prompt_that_differs_from_the_training_task_warns():
    from relia.checks.robot_check import check_task_prompt

    for kind in ("smolvla", "pi05"):
        (w,) = check_task_prompt({"type": kind}, "pick the block", ["put the block in the bin"])
        assert "pick the block" in w.text and "put the block in the bin" in w.text


def test_a_vla_prompt_matching_a_training_task_passes():
    from relia.checks.robot_check import check_task_prompt

    tasks = ["stack", "pick up the block and put it in the bin"]
    assert check_task_prompt({"type": "smolvla"}, " pick up the block and put it in the bin ",
                             tasks) == []  # fmt: skip


def test_policies_without_a_prompt_are_not_checked():
    from relia.checks.robot_check import check_task_prompt

    for kind in ("act", "diffusion"):
        assert check_task_prompt({"type": kind}, "anything", ["something else"]) == []
