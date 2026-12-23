"""Tester: a Hub dataset id that holds an Isaac-GR00T dataset (meta/modality.json beside
meta/stats.json) is read as GR00T, and pasted huggingface.co links work where a Hub id does.
Anything that isn't a huggingface.co repo link is refused before any network call."""

import io
import json
import urllib.error

import pytest
from test_dataset_stats_formats import MODALITY, _groot_stats

from relia.checks import dataset_stats, preflight
from relia.cli import main

BASE = "https://huggingface.co/datasets/owner/ds/resolve/"


def hub(monkeypatch, files: dict[str, dict], asked: list | None = None):
    """Fake the Hub: files by name under meta/; any other name is a 404."""

    def fake(url, timeout):
        if asked is not None:
            asked.append(url)
        name = url.rsplit("/meta/", 1)[1]
        if name not in files:
            raise urllib.error.HTTPError(url, 404, "Entry not found", None, None)
        return io.BytesIO(json.dumps(files[name], allow_nan=True).encode())

    monkeypatch.setattr(dataset_stats.urllib.request, "urlopen", fake)


def groot_files(**changes):
    info = {"total_frames": 500, "total_episodes": 5,
            "features": {"action": {"dtype": "float32", "shape": [6]}}}  # fmt: skip
    return {"modality.json": MODALITY, "stats.json": _groot_stats(**changes), "info.json": info}


def test_a_hub_groot_dataset_is_read_as_groot_with_slice_names(monkeypatch, capsys):
    hub(monkeypatch, groot_files(**{"observation.state": {"std": [0.5] * 5 + [1e-7]}}))
    assert main(["check-demos", "owner/ds", "--stats-only", "--json"]) == 1
    got = json.loads(capsys.readouterr().out)
    assert got["format"] == "groot"
    (f,) = [f for f in got["findings"] if f["issue"] == "near_zero_std"]
    assert f["name"] == "state.gripper[5]"


def test_hub_groot_action_bounds_follow_the_modality_slices(monkeypatch):
    hub(monkeypatch, groot_files())
    b = dataset_stats.action_bounds("owner/ds")
    assert b["format"] == "groot" and [p["key"] for p in b["parts"]] == ["single_arm", "gripper"]
    assert b["names"][5] == "action.gripper[5]"


def test_a_hub_lerobot_dataset_is_unchanged_when_modality_is_404(monkeypatch, capsys):
    asked = []
    stats = _groot_stats()
    info = {"total_frames": 500, "total_episodes": 5,
            "features": {"action": {"dtype": "float32", "shape": [6]}}}  # fmt: skip
    hub(monkeypatch, {"info.json": info, "stats.json": stats}, asked)
    assert main(["check-demos", "owner/ds", "--stats-only", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["format"] == "lerobot"
    assert asked[0] == BASE + "main/meta/modality.json"
    assert dataset_stats.action_bounds("owner/ds")["format"] == "lerobot"


def test_a_server_error_on_modality_is_an_error_not_a_lerobot_dataset(monkeypatch, capsys):
    def down(url, timeout):
        raise urllib.error.HTTPError(url, 503, "Service Unavailable", None, None)

    monkeypatch.setattr(dataset_stats.urllib.request, "urlopen", down)
    assert main(["check-demos", "owner/ds", "--stats-only", "--json"]) == 2
    assert "503" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize(
    ("link", "rev"),
    [
        ("https://huggingface.co/datasets/owner/ds", "main"),
        ("https://huggingface.co/datasets/owner/ds/", "main"),
        ("https://huggingface.co/datasets/owner/ds/tree/main", "main"),
        ("https://huggingface.co/datasets/owner/ds/tree/v2.1", "v2.1"),
    ],
)
def test_a_pasted_dataset_link_reads_that_dataset(monkeypatch, capsys, link, rev):
    asked = []
    hub(monkeypatch, groot_files(), asked)
    assert main(["check-demos", link, "--stats-only"]) == 0
    assert asked and all(u.startswith(BASE + rev + "/meta/") for u in asked)


def test_a_pasted_model_link_reads_that_checkpoint(monkeypatch):
    seen = []

    def fake(url, timeout):
        seen.append(url)
        return io.BytesIO(b'{"type": "act"}')

    monkeypatch.setattr(preflight.urllib.request, "urlopen", fake)
    for link in ("https://huggingface.co/lerobot/smolvla_libero",
                 "https://huggingface.co/lerobot/smolvla_libero/"):  # fmt: skip
        assert preflight.load_config(link) == {"type": "act"}
    assert seen == ["https://huggingface.co/lerobot/smolvla_libero/resolve/main/config.json"] * 2


BAD = [
    "https://evil.com/datasets/owner/ds",
    "http://huggingface.co/datasets/owner/ds",
    "https://huggingface.co.evil.com/datasets/owner/ds",
    "https://user@huggingface.co/datasets/owner/ds",
    "https://huggingface.co:8443/datasets/owner/ds",
    "https://huggingface.co/datasets/owner/../ds",
    "https://huggingface.co/datasets/owner/ds?x=1",
    "https://huggingface.co/datasets/owner/ds#x",
    "https://huggingface.co/datasets/owner/%2e%2e",
    "https://huggingface.co/datasets/owner/ds/blob/main/x.json",
    "https://huggingface.co/datasets/owner",
    "https://huggingface.co/owner/ds",  # a model link where a dataset is asked for
]


@pytest.mark.parametrize("link", BAD)
def test_other_links_exit_2_without_a_network_call(monkeypatch, capsys, link):
    def no_network(*a, **k):
        raise AssertionError("urlopen called")

    monkeypatch.setattr(dataset_stats.urllib.request, "urlopen", no_network)
    assert main(["check-demos", link, "--stats-only", "--json"]) == 2
    assert "Hugging Face" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize(
    "link",
    [
        "https://evil.com/owner/model",
        "https://huggingface.co/datasets/owner/ds",  # a dataset link where a model is asked for
        "https://huggingface.co/owner/../model",
        "https://x@huggingface.co/owner/model",
    ],
)
def test_other_model_links_are_refused_before_any_network_call(monkeypatch, link):
    def no_network(*a, **k):
        raise AssertionError("urlopen called")

    monkeypatch.setattr(preflight.urllib.request, "urlopen", no_network)
    with pytest.raises(ValueError, match="Hugging Face"):
        preflight.load_config(link)


def test_check_eval_reads_a_model_link_and_says_lerobot_needs_the_id(monkeypatch, capsys):
    monkeypatch.setattr(preflight.urllib.request, "urlopen",
                        lambda url, timeout: io.BytesIO(b'{"type": "act"}'))  # fmt: skip
    cmd = ("lerobot-eval --policy.path=https://huggingface.co/lerobot/act_x/ --env.type=aloha "
           "--eval.n_episodes=100")  # fmt: skip
    assert main(["check-eval", cmd]) == 0
    out = capsys.readouterr().out
    assert "lerobot loads a Hub id" in out and "--policy.path=lerobot/act_x." in out
