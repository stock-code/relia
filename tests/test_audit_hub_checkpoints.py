"""scripts/audit_hub_checkpoints.py, offline: a model is judged against a simulator only when its
card names one, every model is accounted for, and an error is never counted as a silent trap."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("ckpt_audit", SCRIPTS / "audit_hub_checkpoints.py")
ckpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ckpt)

IMAGE = {"type": "VISUAL", "shape": [3, 256, 256]}
STATE = {"type": "STATE", "shape": [8]}
CAMS = {"observation.images.image": IMAGE, "observation.images.image2": IMAGE}


def _smolvla(**kw):
    return {"type": "smolvla", "chunk_size": 50, "n_action_steps": 50,
            "input_features": {**CAMS, "observation.state": STATE}, **kw}  # fmt: skip


@pytest.mark.parametrize("tags,env", [
    (["dataset:HuggingFaceVLA/libero"], "libero"),
    (["dataset:aopolin-lv/libero_spatial_no_noops_lerobot_v21", "robotics"], "libero"),
    (["dataset:lerobot/aloha_sim_transfer_cube_human"], "aloha:AlohaTransferCube-v0"),
    (["dataset:lerobot/pusht"], "pusht"),
    (["dataset:leledeyuan/pusht-real2"], ""),  # a real robot pushing a T
    (["dataset:lerobot/aloha_static_coffee"], ""),  # a real ALOHA
    (["dataset:lerobot/pusht", "dataset:HuggingFaceVLA/libero"], ""),  # two envs
    (["dataset:HuggingFaceVLA/libero", "dataset:me/my_robot"], ""),
    (["robotics"], ""), ([], ""),
])  # fmt: skip
def test_an_env_is_read_only_from_a_simulated_benchmark_dataset(tags, env):
    assert ckpt.benchmark(tags) == env


def test_the_draw_is_repeatable_and_no_model_is_in_two_groups():
    tags = [["dataset:HuggingFaceVLA/libero"], ["dataset:me/robot"]]
    listed = [{"id": f"o/m{i:03}", "sha": f"{i:040x}", "downloads": i % 40, "tags": tags[i % 2]}
              for i in range(200)]  # fmt: skip
    a = ckpt.draw(listed, 10, 20, 30, 0)
    assert a == ckpt.draw(listed[::-1], 10, 20, 30, 0) != ckpt.draw(listed, 10, 20, 30, 1)
    assert len({m["id"] for m in a}) == 60
    assert all(m["env"] == "libero" for m in a if m["group"] == "benchmark")


@pytest.mark.parametrize("config,stops", [
    (_smolvla(), False),
    (_smolvla(input_features={**CAMS, "observation.images.empty_camera_0": IMAGE},
              empty_cameras=1), False),
    (_smolvla(input_features={**CAMS, "observation.images.empty_camera_0": IMAGE}), True),
    (_smolvla(input_features={"observation.images.camera1": IMAGE}), True),
    (_smolvla(input_features={"observation.images.image": {"shape": [256, 256, 3]}}), True),
    (_smolvla(input_features={**CAMS, "observation.state": {"shape": [6]}}), True),
    ({**_smolvla(), "type": "wall_x"}, True),
    # a fork's policy type, and a fork's field on a policy lerobot does have
    ({**_smolvla(), "type": "smolvla_align"}, True),
    (_smolvla(n_state_dim=8), True),
    # lerobot's own X-VLA step turns LIBERO's 8 state numbers into 9
    (_smolvla(type="xvla"), True),
    (_smolvla(type="xvla", input_features={**CAMS, "observation.state": {"shape": [9]}}), False),
    # GR00T N1.5: the field is still known, any value but none is refused
    (_smolvla(type="groot", tokenizer_assets_repo="lerobot/eagle2hg-processor-groot-n1p5"), True),
    (_smolvla(type="groot", tokenizer_assets_repo=None), False),
])  # fmt: skip
def test_which_configs_lerobot_refuses(config, stops):
    assert ckpt.stops("libero", config) is stops


@pytest.mark.parametrize("features", [["x"], {"observation.images.image": None}, {}, None, "x"])
def test_an_oddly_shaped_config_is_counted_not_a_crash(monkeypatch, features):
    monkeypatch.setattr(ckpt.pf, "load_config", lambda link: _smolvla(input_features=features))
    got = ckpt.check({"id": "o/m", "sha": "a", "group": "benchmark", "env": "libero"}, waits=())
    assert got["unreadable"] == "not a policy config (no type or input_features)"


def test_the_summary_accounts_for_every_model_and_a_rerun_repeats_it(monkeypatch, tmp_path):
    listed = [{"id": f"o/m{i}", "sha": f"{i:040x}", "downloads": 0,
               "tags": ["dataset:HuggingFaceVLA/libero"]} for i in range(8)]  # fmt: skip
    configs = {
        "o/m0": _smolvla(), "o/m1": _smolvla(input_features={"observation.images.top": IMAGE}),
        "o/m2": {"type": "act", "chunk_size": 100, "n_action_steps": 100,
                 "input_features": {**CAMS, "observation.state": STATE}},
        "o/m3": {"architectures": ["Llama"]}, "o/m4": [1],
    }  # fmt: skip

    def load(link):
        name = "/".join(link.split("/")[3:5])
        if name not in configs:
            raise OSError("HTTP Error 404: Not Found")
        return configs[name]

    monkeypatch.setattr(ckpt, "hub_list", lambda: listed)
    monkeypatch.setattr(ckpt.pf, "load_config", load)
    monkeypatch.setattr(ckpt.pf, "lerobot_before_071", ckpt.pf.lerobot_before_071)
    out, again = tmp_path / "a.json", tmp_path / "b.json"
    argv = ["--out", str(out), "--popular", "0", "--random", "0", "--benchmark", "8"]
    assert ckpt.main(argv) == 0
    got = json.loads(out.read_text())["benchmark"]
    assert got["sampled"] == 8 == got["readable"] + sum(got["unreadable"].values())
    assert got["unreadable"] == {
        "no config.json": 3, "not a policy config (no type or input_features)": 1,
        "malformed config.json": 1,
    }  # fmt: skip
    env = got["envs"]["libero"]
    assert [env[k]["k"] for k in ("lerobot_stops_with_an_error", "runs_with_a_known_trap",
                                  "runs_with_no_known_trap")] == [1, 1, 1]  # fmt: skip
    assert set(env["runs_with_a_known_trap_by_trap"]) == {"#5185", "#4614"}
    assert ckpt.main(["--rerun", str(out), "--out", str(again)]) == 0
    assert again.read_text() == out.read_text()
