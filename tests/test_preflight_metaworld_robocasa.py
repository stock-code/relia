"""`relia check-eval` on lerobot's Meta-World and RoboCasa envs (lerobot 0.7.1 and main).
Meta-World renders 480x480 under observation.image whatever is asked (lerobot #5830), and its
config has no observation_width/height to change that; RoboCasa renders 256x256 from three
cameras named by --env.camera_name. Both send a real instruction."""

from relia.checks.preflight import ENV_FACTS, preflight


def ids(warnings):
    return {w.issue for w in warnings}


def cfg(ptype, images, n_steps=10):
    return {
        "type": ptype, "chunk_size": 50, "n_action_steps": n_steps,
        "input_features": {"observation.state": {"shape": [4]},
                           **{k: {"shape": [3, *hw]} for k, hw in images.items()}},
    }  # fmt: skip


MW = ["lerobot-eval", "--env.type=metaworld", "--eval.n_episodes=50"]
RC = ["lerobot-eval", "--env.type=robocasa", "--eval.n_episodes=50"]
RC_CAMS = {f"observation.images.robot0_{c}": (256, 256)
           for c in ("agentview_left", "eye_in_hand", "agentview_right")}  # fmt: skip


def test_the_facts_are_lerobots_defaults():
    mw, rc = ENV_FACTS["metaworld"], ENV_FACTS["robocasa"]
    assert (mw.size, mw.cameras, mw.instruction, mw.task) == (
        (480, 480),
        ("observation.image",),
        True,
        "metaworld-push-v3",
    )
    assert (rc.size, rc.instruction, rc.task) == ((256, 256), True, "CloseFridge")
    assert rc.cameras == tuple(RC_CAMS)


def test_a_480_metaworld_checkpoint_is_clean():
    assert preflight(MW, cfg("smolvla", {"observation.image": (480, 480)})) == []
    assert preflight(MW, cfg("act", {"observation.image": (480, 480)})) == []


def test_a_metaworld_checkpoint_trained_on_another_size_cites_5830():
    w = preflight(MW, cfg("act", {"observation.image": (96, 96)}))
    assert "#5830" in ids(w)
    text = next(x.text for x in w if x.issue == "#5830")
    assert "96x96" in text and "480x480" in text
    assert "#5185" not in ids(preflight(MW, cfg("smolvla", {"observation.image": (256, 256)})))


def test_metaworld_size_flags_are_refused_and_said():
    w = preflight([*MW, "--env.observation_width=96", "--env.observation_height=96"],
                  cfg("act", {"observation.image": (96, 96)}))  # fmt: skip
    [x] = [x for x in w if x.issue == "#5830"]
    assert "--env.observation_width" in x.text and "480x480" in x.text


def test_a_metaworld_camera_key_mismatch_asks_for_a_rename_map():
    c = cfg("act", {"observation.images.top": (480, 480)})
    assert "#4578" in ids(preflight(MW, c))
    assert "#4578" not in ids(
        preflight([*MW, '--rename_map={"observation.image": "observation.images.top"}'], c)
    )


def test_robocasa_defaults_are_clean():
    assert preflight(RC, cfg("smolvla", RC_CAMS)) == []


def test_robocasa_size_flags_are_read():
    small = {k: (128, 128) for k in RC_CAMS}
    assert "#5185" in ids(preflight(RC, cfg("smolvla", small)))
    flags = ["--env.observation_height=128", "--env.observation_width=128"]
    assert preflight([*RC, *flags], cfg("smolvla", small)) == []


def test_robocasa_camera_name_picks_the_cameras_the_env_produces():
    two = {"observation.images.robot0_agentview_left": (256, 256),
           "observation.images.robot0_eye_in_hand": (256, 256)}  # fmt: skip
    cmd = [*RC, "--env.camera_name=robot0_agentview_left,robot0_eye_in_hand"]
    assert preflight(cmd, cfg("act", two)) == []
    w = preflight([*RC, "--env.camera_name=robot0_agentview_left"], cfg("act", two))
    assert "#4578" in ids(w)
    assert "robot0_eye_in_hand" in next(x.text for x in w if x.issue == "#4578")


def test_a_clean_run_lists_5830_among_the_checks(tmp_path, capsys):
    import json

    from relia.cli import main

    (tmp_path / "config.json").write_text(json.dumps(cfg("act", {"observation.image": (480, 480)})))
    assert main(["check-eval", f"lerobot-eval --policy.path={tmp_path} --env.type=metaworld"]) == 0
    assert "#5830" in capsys.readouterr().out
