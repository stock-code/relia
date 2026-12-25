"""`relia check-eval`: catch the setup traps that fake a lerobot-eval number, before it runs.
Each check comes from a public lerobot issue; configs mirror real Hub checkpoints."""

import json

import pytest

from relia.checks import preflight as preflight_module
from relia.checks.preflight import notes, preflight
from relia.cli import main

SMOLVLA_LIBERO = {  # lerobot/smolvla_libero config.json (2026-11)
    "type": "smolvla", "chunk_size": 50, "n_action_steps": 50,
    "input_features": {
        "observation.state": {"shape": [8]},
        "observation.images.camera1": {"shape": [3, 256, 256]},
        "observation.images.camera2": {"shape": [3, 256, 256]},
    },
}  # fmt: skip
SMOLVLA_ALOHA = {
    "type": "smolvla", "chunk_size": 50, "n_action_steps": 50,
    "input_features": {
        "observation.images.top": {"shape": [3, 480, 640]},
        "observation.state": {"shape": [14]},
    },
}  # fmt: skip
LIBERO = [
    "lerobot-eval",
    "--policy.path=lerobot/smolvla_libero",
    "--env.type=libero",
    "--env.task=libero_object",
]


def ids(warnings):
    return {w.issue for w in warnings}


def test_the_shipped_smolvla_libero_command_hits_three_traps():
    w = preflight(LIBERO, SMOLVLA_LIBERO)
    assert {"#5185", "#4614", "#4578"} <= ids(w)
    size = next(x for x in w if x.issue == "#5185")
    assert "256x256" in size.text and "360x360" in size.text


def test_fixing_each_flag_clears_its_warning():
    fixed = [
        *LIBERO,
        "--env.observation_height=256", "--env.observation_width=256", "--policy.n_action_steps=10",
        '--rename_map={"observation.images.image": "observation.images.camera1", '
        '"observation.images.image2": "observation.images.camera2"}',
    ]  # fmt: skip
    assert not ids(preflight(fixed, SMOLVLA_LIBERO)) & {"#5185", "#4614", "#4578"}


def test_a_vla_on_aloha_without_an_instruction_is_flagged():
    # a task lerobot 0.7.1 still sends its gym id (known tasks: see the 0.7.1 tests below)
    cmd = ["lerobot-eval", "--policy.path=x", "--env.type=aloha", "--env.task=AlohaPegs-v0"]
    assert "#5373" in ids(preflight(cmd, SMOLVLA_ALOHA))
    assert "#5373" not in ids(
        preflight([*cmd, "--env.instruction=Pick up the cube."], SMOLVLA_ALOHA)
    )


def test_few_episodes_get_the_interval_they_buy():
    w = preflight([*LIBERO, "--eval.n_episodes=10"], SMOLVLA_LIBERO)
    n = next(x for x in w if x.issue == "episodes")
    assert "10 episodes" in n.text and "points" in n.text


def test_unknown_env_only_runs_the_generic_checks():
    cmd = ["lerobot-eval", "--policy.path=x", "--env.type=vlabench"]
    assert not ids(preflight(cmd, SMOLVLA_LIBERO)) & {"#5185", "#4578", "#5373"}


def test_cli_prints_warnings_and_strict_exits_1(tmp_path, capsys):
    cfg = tmp_path / "ckpt"
    cfg.mkdir()
    (cfg / "config.json").write_text(__import__("json").dumps(SMOLVLA_LIBERO))
    cmd = " ".join([LIBERO[0], f"--policy.path={cfg}", *LIBERO[2:]])
    assert main(["check-eval", cmd]) == 0
    out = capsys.readouterr().out
    assert "#5185" in out and "github.com/huggingface/lerobot/issues/4614" in out
    assert main(["check-eval", cmd, "--strict"]) == 1


def test_cli_needs_a_policy_path(capsys):
    assert main(["check-eval", "lerobot-eval --env.type=libero"]) == 2
    assert "--policy.path" in capsys.readouterr().err


def test_a_rename_map_whose_quotes_the_shell_stripped_still_counts():
    # Found on the first real run: `relia check-eval '... --rename_map={"a": "b"}'` reaches us
    # through shlex as {a:b}, which is not JSON.
    cmd = [
        *LIBERO,
        "--rename_map={observation.images.image: observation.images.camera1, "
        "observation.images.image2: observation.images.camera2}",
    ]
    assert "#4578" not in ids(preflight(cmd, SMOLVLA_LIBERO))


def test_libero_runs_past_50_episodes_replay_starting_states():
    # Found 2026-11-18: --seed doesn't pick LIBERO's starting state, so episodes past the 50th
    # replay them, and intervals that count episodes come out too narrow.
    assert "starts" in ids(preflight([*LIBERO, "--eval.n_episodes=80"], SMOLVLA_LIBERO))
    assert "starts" not in ids(preflight([*LIBERO, "--eval.n_episodes=50"], SMOLVLA_LIBERO))
    w = preflight([*LIBERO, "--eval.n_episodes=80"], SMOLVLA_LIBERO)
    assert "--seed" in next(x for x in w if x.issue == "starts").text


def test_the_chunk_length_warning_quotes_intervals_that_count_starting_states():
    text = next(x for x in preflight(LIBERO, SMOLVLA_LIBERO) if x.issue == "#4614").text
    assert "+14 to +25" in text and "+16 to +23" not in text


XVLA_LIBERO = {  # lerobot/xvla-libero config.json (2026-11)
    "type": "xvla", "chunk_size": 30, "n_action_steps": 30,
    "input_features": {
        "observation.images.image": {"shape": [3, 256, 256]},
        "observation.images.image2": {"shape": [3, 256, 256]},
        "observation.state": {"shape": [9]},
        "observation.images.empty_camera_0": {"shape": [3, 224, 224]},
    },
}  # fmt: skip
XVLA = [
    "lerobot-eval",
    "--policy.path=lerobot/xvla-libero",
    "--env.type=libero",
    "--env.task=libero_spatial",
]


def test_xvla_on_libero_needs_absolute_control():
    w = preflight(XVLA, XVLA_LIBERO)
    mode = next(x for x in w if x.issue == "control")
    assert "0/100" in mode.text and "--env.control_mode=absolute" in mode.text


def test_an_xvla_trained_on_plain_libero_actions_is_not_sent_to_absolute_control():
    # bensturgis/xvla-libero-07: 7 action numbers and 8 state numbers, trained on relative actions
    config = {
        **XVLA_LIBERO,
        "action_mode": "auto",
        "input_features": {**XVLA_LIBERO["input_features"], "observation.state": {"shape": [8]}},
        "output_features": {"action": {"shape": [7]}},
    }
    for flags in ([], ["--env.control_mode=absolute"]):
        w = preflight([*XVLA, *flags], config)
        assert ids(w) == {"control"}
        assert "--env.control_mode=absolute." not in w[0].text and "relative" in w[0].text
        assert "9 state numbers" in w[0].text and "at least 10 action numbers" in w[0].text
        assert "69/100" in w[0].text and "2/100" in w[0].text


@pytest.mark.parametrize("odd", [["action"], "x", {"action": None}, {"action": "x"}, {}, None])
def test_oddly_shaped_output_features_are_unknown_not_a_crash(odd):
    assert "#4614" in ids(preflight(LIBERO, {**SMOLVLA_LIBERO, "output_features": odd}))
    w = preflight(XVLA, {**XVLA_LIBERO, "output_features": odd})
    assert "--env.control_mode=absolute" in w[0].text


def test_the_documented_xvla_command_is_clean():
    # Measured: 468/500 at 360 px with absolute control, the whole 30-step chunk, and the
    # padding camera left empty. None of those may warn.
    w = preflight([*XVLA, "--env.control_mode=absolute"], XVLA_LIBERO)
    assert ids(w) == set()


def pi(ptype, *cams):
    """A pi0 / pi05 / smolvla config whose image features come in this order (as lerobot stores
    them in config.json), plus the state."""
    feats = {f"observation.images.{c}": {"shape": [3, 224, 224]} for c in cams}
    return {"type": ptype, "input_features": {**feats, "observation.state": {"shape": [8]}}}


def renamed(**m):
    pairs = ", ".join(f'"observation.images.{k}": "observation.images.{v}"' for k, v in m.items())
    return f"--rename_map={{{pairs}}}"


def test_a_missing_camera_before_a_present_one_shifts_the_slots():
    # lerobot #5118: the cameras present are packed first, blanks appended after, so a missing
    # first camera puts the second camera's image in the first slot.
    cfg = pi("pi05", "base", "wrist", "empty_camera_0")
    w = preflight([*LIBERO, renamed(image2="wrist")], cfg)  # base missing, wrist present
    assert "#5118" in ids(w)
    text = next(x for x in w if x.issue == "#5118").text
    assert "observation.images.wrist" in text and "observation.images.base" in text
    for ptype in ("pi0", "smolvla"):
        assert "#5118" in ids(
            preflight([*LIBERO, renamed(image2="wrist")], pi(ptype, "base", "wrist"))
        )


def test_a_missing_last_camera_or_another_policy_does_not_shift():
    cfg = pi("pi05", "base", "wrist", "empty_camera_0")
    assert "#5118" not in ids(preflight([*LIBERO, renamed(image="base")], cfg))  # wrist last
    assert "#5118" not in ids(preflight(LIBERO, cfg))  # nothing present to shift
    ok = renamed(image="base", image2="wrist")
    assert "#5118" not in ids(preflight([*LIBERO, ok], cfg))  # empty_camera is padding, last
    act = pi("act", "base", "wrist")
    assert "#5118" not in ids(preflight([*LIBERO, renamed(image2="wrist")], act))


MOLMO = {"type": "molmoact2", "dtype": "bfloat16", "device": "cpu", "input_features": {}}


def test_molmoact_in_bfloat16_on_apple_silicon_is_flagged():
    # lerobot #5375: bf16 autocast on MPS returned actions up to 26.5 degrees off CPU float32.
    cmd = ["lerobot-eval", "--policy.path=x", "--policy.device=mps"]
    assert "#5375" in ids(preflight(cmd, MOLMO))
    assert "#5375" in ids(preflight(cmd, {**MOLMO, "dtype": None}))  # config default: bf16
    assert "#5375" not in ids(preflight([*cmd, "--policy.dtype=float32"], MOLMO))
    assert "#5375" not in ids(preflight(cmd, {**MOLMO, "dtype": "float32"}))  # the Hub release
    assert "#5375" not in ids(preflight(["lerobot-eval", "--policy.device=cuda"], MOLMO))
    assert "#5375" in ids(preflight(["lerobot-eval"], {**MOLMO, "device": "mps"}))


PI05_HUB = pi("pi05", "image", "image2", "empty_camera_0")  # lerobot/pi05_libero_finetuned_v044
SERVER = [
    "lerobot-policy-server", "--deployment=libero", "--semantics=libero",
    "--model.repo_or_path=lerobot/pi05_libero_finetuned_v044", "--model.device=mps",
]  # fmt: skip


def test_the_policy_server_serving_pi05_with_an_empty_camera_is_flagged():
    # lerobot #5525: clients must send empty_camera_0 and it is then read as a real image, and
    # server sampling can't be seeded.
    w = preflight(SERVER, PI05_HUB)
    assert "#5525" in ids(w)
    assert "empty_camera_0" in next(x for x in w if x.issue == "#5525").text
    assert "#5525" not in ids(preflight(["lerobot-eval", "--env.type=libero"], PI05_HUB))
    assert "#5525" not in ids(preflight(SERVER, pi("pi05", "image", "image2")))


def test_cli_reads_the_server_s_checkpoint_and_lists_the_new_checks(tmp_path, capsys):
    cfg = tmp_path / "ckpt"
    cfg.mkdir()
    (cfg / "config.json").write_text(__import__("json").dumps(PI05_HUB))
    cmd = " ".join([SERVER[0], f"--model.repo_or_path={cfg}", *SERVER[1:3]])
    assert main(["check-eval", cmd]) == 0
    assert "#5525" in capsys.readouterr().out
    clean = " ".join(["lerobot-eval", f"--policy.path={cfg}", "--eval.n_episodes=50"])
    (cfg / "config.json").write_text(__import__("json").dumps(pi("act", "image")))
    assert main(["check-eval", clean]) == 0
    out = capsys.readouterr().out
    assert all(n in out for n in ("#5118", "#5375", "#5525"))


# lerobot-eval (draccus) takes `--key value` as well as `--key=value` (relia#204).
SPACED = [
    "lerobot-eval",
    "--policy.path", "lerobot/smolvla_libero",
    "--env.type", "libero",
    "--env.task", "libero_object",
]  # fmt: skip


def test_space_separated_flags_hit_the_same_traps_as_equals_flags():
    assert ids(preflight(SPACED, SMOLVLA_LIBERO)) == ids(preflight(LIBERO, SMOLVLA_LIBERO))
    fixed = [
        *SPACED,
        "--env.observation_height", "256", "--env.observation_width", "256",
        "--policy.n_action_steps", "10",
        "--rename_map", '{"observation.images.image": "observation.images.camera1", '
        '"observation.images.image2": "observation.images.camera2"}',
    ]  # fmt: skip
    assert not ids(preflight(fixed, SMOLVLA_LIBERO)) & {"#5185", "#4614", "#4578"}


def test_mixed_flag_styles_are_all_read():
    cmd = [
        "lerobot-eval", "--policy.path=lerobot/smolvla_libero",
        "--env.type", "libero", "--eval.n_episodes", "10",
    ]  # fmt: skip
    assert {"#5185", "#4614", "#4578", "episodes"} <= ids(preflight(cmd, SMOLVLA_LIBERO))


def test_a_flag_with_no_value_does_not_swallow_the_next_flag():
    from relia.checks.preflight import parse

    flags = parse(["lerobot-eval", "--policy.use_amp", "--env.type", "libero"])
    assert flags["env.type"] == "libero" and flags["policy.use_amp"] == ""


def test_the_cli_reads_a_space_separated_policy_path(tmp_path, capsys):
    cfg = tmp_path / "ckpt"
    cfg.mkdir()
    (cfg / "config.json").write_text(__import__("json").dumps(SMOLVLA_LIBERO))
    assert main(["check-eval", f"lerobot-eval --policy.path {cfg} --env.type libero"]) == 0
    assert "#5185" in capsys.readouterr().out


def test_bad_flag_values_exit_2_with_the_flag_named(tmp_path, capsys):
    cfg = tmp_path / "ckpt"
    cfg.mkdir()
    (cfg / "config.json").write_text(__import__("json").dumps(SMOLVLA_LIBERO))
    base = f"lerobot-eval --policy.path={cfg} --env.type=libero"
    for bad, flag in [
        ("--eval.n_episodes=0", "eval.n_episodes"),
        ("--eval.n_episodes=-5", "eval.n_episodes"),
        ("--eval.n_episodes abc", "eval.n_episodes"),
        ("--env.observation_height=foo", "env.observation_height"),
        ("--policy.n_action_steps=2.5", "policy.n_action_steps"),
    ]:
        assert main(["check-eval", f"{base} {bad}"]) == 2, bad
        assert flag in capsys.readouterr().err, bad


def test_unmatched_quotes_exit_2(capsys):
    assert main(["check-eval", "lerobot-eval --policy.path=x --env.instruction='pick up"]) == 2
    assert "quot" in capsys.readouterr().err.lower()


def test_the_instruction_hint_points_at_the_merged_flag():
    cmd = ["lerobot-eval", "--policy.path=x", "--env.type=aloha", "--env.task=AlohaPegs-v0"]
    hint = next(w for w in preflight(cmd, SMOLVLA_ALOHA) if w.issue == "#5373")
    assert "--env.instruction" in hint.text and "#5390" not in hint.text


def test_a_rename_map_that_is_not_a_mapping_reads_as_empty():
    from relia.checks.preflight import _rename_map

    assert _rename_map("5") == {} and _rename_map("true") == {}


# Notes: lerobot bugs worth knowing about that don't make this run's number wrong. They are
# printed, but never count as traps, so --strict, guard and race-eval --strict ignore them.
FINETUNED = {**SMOLVLA_LIBERO, "train_expert_only": False}
MINE = ["lerobot-eval", "--policy.path=me/smolvla_mine", "--env.type=libero"]


def test_a_smolvla_fine_tuned_with_the_whole_vlm_gets_the_frozen_layer_note():
    # lerobot #5755: since #4019 (lerobot 0.6.1), train_expert_only=False freezes the last VLM
    # layer's k_proj/v_proj, which the action expert reads.
    n = [x for x in notes(MINE, FINETUNED) if x.issue == "#5755"]
    assert n and "0.6.1" in n[0].text and "k_proj" in n[0].text
    assert "#5755" not in ids(notes(MINE, {**FINETUNED, "train_expert_only": True}))
    assert "#5755" not in ids(notes(MINE, SMOLVLA_LIBERO))  # not set: lerobot's default, True
    assert "#5755" not in ids(notes(["lerobot-eval"], {**FINETUNED, "type": "pi05"}))


def test_lerobot_s_own_smolvla_libero_is_not_noted():
    # #5755 compared its weights with the base VLM: layer 15's k_proj/v_proj moved like the others.
    assert "#5755" not in ids(notes(LIBERO, FINETUNED))


def test_the_policy_server_gets_the_tf32_pin_note():
    # lerobot #5549: the artifact pin leaves out model.tf32.
    n = [x for x in notes(SERVER, PI05_HUB) if x.issue == "#5549"]
    assert n and "tf32" in n[0].text
    assert "True" in notes([*SERVER, "--model.tf32=true"], PI05_HUB)[0].text
    assert "#5549" not in ids(notes(LIBERO, SMOLVLA_LIBERO))


def test_notes_are_not_traps():
    assert not ids(preflight(MINE, FINETUNED)) & {"#5755", "#5549"}
    assert not ids(preflight(SERVER, PI05_HUB)) & {"#5755", "#5549"}


def test_cli_prints_notes_and_strict_ignores_them(tmp_path, capsys):
    import json

    cfg = tmp_path / "ckpt"
    cfg.mkdir()
    (cfg / "config.json").write_text(json.dumps({**FINETUNED, "n_action_steps": 10}))
    cmd = (f"lerobot-eval --policy.path={cfg} --env.type=libero --eval.n_episodes=50 "
           "--env.observation_height=256 --env.observation_width=256 "
           "--rename_map={\"observation.images.image\":\"observation.images.camera1\","
           "\"observation.images.image2\":\"observation.images.camera2\"}")  # fmt: skip
    assert main(["check-eval", cmd, "--strict"]) == 0
    out = capsys.readouterr().out
    assert "No known traps" in out and "#5755" in out and "Worth knowing" in out
    assert main(["check-eval", cmd, "--strict", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] == "ok" and d["warnings"] == [] and d["exit_code"] == 0
    assert [n["issue"] for n in d["notes"]] == ["#5755"]


# lerobot 0.7.1: what changed for check-eval (stock-code/relia#42).
PI0_FAST = {"type": "pi0_fast", "input_features": {}}


@pytest.fixture
def lerobot_071(monkeypatch):
    monkeypatch.setattr(preflight_module, "lerobot_before_071", lambda: False)


@pytest.fixture
def lerobot_070(monkeypatch):
    monkeypatch.setattr(preflight_module, "lerobot_before_071", lambda: True)


def test_aloha_and_pusht_known_tasks_send_their_instruction_since_0_7_1(lerobot_071):
    """lerobot #5390 (0.7.1) sends ALOHA and PushT their dataset's instruction for the known
    tasks, so #5373 is a note for those (still true on 0.7.0 and earlier), not a trap."""
    for env, task in [("aloha", "AlohaTransferCube-v0"), ("aloha", "AlohaInsertion-v0"),
                      ("pusht", "PushT-v0"), ("aloha", None)]:  # fmt: skip
        cmd = ["lerobot-eval", "--policy.path=x", f"--env.type={env}"]
        cmd += [f"--env.task={task}"] if task else []  # aloha's default task is a known one
        assert "#5373" not in ids(preflight(cmd, SMOLVLA_ALOHA)), task
        note = next(n for n in notes(cmd, SMOLVLA_ALOHA) if n.issue == "#5373")
        assert "0.7.0" in note.text and "--env.instruction" in note.text


def test_with_lerobot_0_7_0_installed_a_known_task_is_still_a_trap(lerobot_070):
    """relia's own [sim] extra installs lerobot 0.7.0, where every ALOHA/PushT task gets its id."""
    cmd = ["lerobot-eval", "--policy.path=x", "--env.type=pusht"]
    trap = next(w for w in preflight(cmd, SMOLVLA_ALOHA) if w.issue == "#5373")
    assert "older than 0.7.1" in trap.text
    assert "#5373" not in ids(notes(cmd, SMOLVLA_ALOHA))


def test_an_aloha_task_without_a_reference_instruction_is_still_a_trap(lerobot_071):
    cmd = ["lerobot-eval", "--policy.path=x", "--env.type=aloha", "--env.task=AlohaPegs-v0"]
    trap = next(w for w in preflight(cmd, SMOLVLA_ALOHA) if w.issue == "#5373")
    assert "AlohaPegs-v0" in trap.text and "--env.instruction" in trap.text
    assert "#5373" not in ids(notes(cmd, SMOLVLA_ALOHA))


def test_a_rename_map_sending_two_keys_to_one_name_is_flagged():
    """lerobot #5316: 0.7.0 and earlier silently dropped one of the two keys; 0.7.1 stops."""
    cmd = [*LIBERO, '--rename_map={"observation.images.image": "observation.images.camera1", '
           '"observation.images.image2": "observation.images.camera1"}']  # fmt: skip
    trap = next(w for w in preflight(cmd, SMOLVLA_LIBERO) if w.issue == "#5316")
    assert "observation.images.camera1" in trap.text
    ok = [*LIBERO, '--rename_map={"observation.images.image": "observation.images.camera1", '
          '"observation.images.image2": "observation.images.camera2"}']  # fmt: skip
    assert "#5316" not in ids(preflight(ok, SMOLVLA_LIBERO))


def test_the_removed_top_level_trust_remote_code_flag_is_flagged():
    """lerobot #5276: 0.7.1's lerobot-eval stops on --trust_remote_code."""
    trap = next(w for w in preflight([*LIBERO, "--trust_remote_code=true"], SMOLVLA_LIBERO)
                if w.issue == "#5276")  # fmt: skip
    assert "--env.trust_remote_code=true" in trap.text
    assert "#5276" not in ids(preflight(LIBERO, SMOLVLA_LIBERO))
    server = ["lerobot-env-server", "--envhub=lerobot/x", "--trust_remote_code=true"]
    assert "#5276" not in ids(preflight(server, {}))  # the env server still takes it


def test_pi0_fast_fineart_and_wall_x_need_explicit_trust_remote_code():
    """lerobot #5384 (0.7.1): their tokenizers load custom code only with the caller's consent;
    a saved checkpoint can't give it."""
    for ptype in ("pi0_fast", "fineart_vla", "wall_x"):
        cmd = ["lerobot-eval", "--policy.path=x", "--env.type=libero"]
        trap = next(w for w in preflight(cmd, {**PI0_FAST, "type": ptype}) if w.issue == "#5384")
        assert "--policy.trust_remote_code=true" in trap.text
        ok = [*cmd, "--policy.trust_remote_code=true"]
        assert "#5384" not in ids(preflight(ok, {**PI0_FAST, "type": ptype}))
    server = ["lerobot-policy-server", "--model.repo_or_path=x"]
    trap = next(w for w in preflight(server, PI0_FAST) if w.issue == "#5384")
    assert "--model.trust_remote_code=true" in trap.text
    assert "#5384" not in ids(preflight([*server, "--model.trust_remote_code=true"], PI0_FAST))
    assert "#5384" not in ids(preflight(LIBERO, SMOLVLA_LIBERO))


def test_strict_passes_a_valid_0_7_1_aloha_command_and_fails_each_new_trap(
    tmp_path, capsys, lerobot_071
):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(SMOLVLA_ALOHA))
    ok = (f"lerobot-eval --policy.path={ckpt} --env.type=aloha "
          "--env.task=AlohaTransferCube-v0 --eval.n_episodes=50")  # fmt: skip
    assert main(["check-eval", ok, "--strict"]) == 0
    renames = """ '--rename_map={"observation.images.top": "a", "observation.state": "a"}'"""
    for extra in [" --trust_remote_code=true", renames]:
        assert main(["check-eval", ok + extra, "--strict"]) == 1, extra
    (ckpt / "config.json").write_text(json.dumps({**SMOLVLA_ALOHA, "type": "pi0_fast"}))
    assert main(["check-eval", ok, "--strict"]) == 1
    capsys.readouterr()


def _libero(config):
    cmd = ["lerobot-eval", "--policy.path=o/n", "--env.type=libero"]
    return {w.issue: w.text for w in preflight(cmd, {**FINETUNED, **config})}


def test_a_config_that_stores_images_height_first_is_read_as_such():
    # 8 of 118 public LIBERO checkpoints (24 Dec 2026) declare [256, 256, 3], not [3, 256, 256];
    # the advice was "trained on 256x3 images ... --env.observation_width=3"
    shape = {"type": "VISUAL", "shape": [256, 256, 3]}
    cams = {"observation.images.image": shape, "observation.images.image2": shape}
    text = _libero({"input_features": cams})["#5185"]
    assert "256x256" in text and "--env.observation_width=256" in text and "256x3 " not in text
    ok = {k: {"type": "VISUAL", "shape": [360, 360, 3]} for k in cams}
    assert "#5185" not in _libero({"input_features": ok})


def test_a_short_chunk_is_not_told_to_play_more_steps_than_it_has():
    # n_action_steps=10 with chunk_size=8 is an error in lerobot's SmolVLAConfig
    for n in (8, 10):
        assert "#4614" not in _libero({"chunk_size": n, "n_action_steps": n})
    assert "#4614" in _libero({"chunk_size": 25, "n_action_steps": 25})
