"""LeRobot v2.1 keeps each episode's stats in meta/episodes_stats.jsonl and has no
meta/stats.json. --stats-only combines them the way lerobot's v2.1 -> v3.0 converter does."""

import io
import json
import urllib.error

import numpy as np
import pytest
from test_dataset_stats_formats import MODALITY

from relia.checks import dataset_stats
from relia.checks.dataset_stats import action_bounds, audit_path, combine_episodes
from relia.cli import main


def _stats(x):
    """What lerobot v2.1 writes for one episode's column (frames x dims)."""
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(), "count": [len(x)]}  # fmt: skip


def _episodes(rng, still=None, n=5, dims=6):
    """Raw columns per episode, of different lengths and centres; `still`: a dim that is constant
    within every episode ("episode") or in the whole dataset ("dataset")."""
    out = []
    for e in range(n):
        x = rng.normal(e, 2, (20 + 13 * e, dims))
        if still == "dataset":
            x[:, 2] = 7.0
        if still == "episode":
            x[:, 2] = 10.0 * e
        out.append(x)
    return out


def _lines(eps, key="action", **more):
    return [json.dumps({"episode_index": e, "stats": {key: _stats(x), **more}})
            for e, x in enumerate(eps)]  # fmt: skip


def _info(dims=6, **changes):
    return {"codebase_version": "v2.1", "total_episodes": 5, "total_frames": 230,
            "features": {"action": {"dtype": "float32", "shape": [dims]}}, **changes}  # fmt: skip


def _folder(tmp_path, lines, info=None, **files):
    meta = tmp_path / "ds" / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps(info or _info()))
    (meta / "episodes_stats.jsonl").write_text("\n".join(lines) + "\n")
    for name, body in files.items():
        (meta / f"{name}.json").write_text(json.dumps(body))
    return str(tmp_path / "ds")


def test_combined_stats_are_those_of_all_the_frames():
    eps = _episodes(np.random.default_rng(0))
    got = combine_episodes(_lines(eps), "x")["action"]
    everything = np.concatenate(eps)
    for field, want in (("mean", everything.mean(0)), ("std", everything.std(0)),
                        ("min", everything.min(0)), ("max", everything.max(0))):  # fmt: skip
        assert np.allclose(got[field], want, rtol=1e-9), field
    assert got["count"] == [len(everything)]


def test_combined_stats_are_lerobots():
    compute = pytest.importorskip("lerobot.datasets.compute_stats")
    rng = np.random.default_rng(1)
    rows = []
    for e in range(6):
        n = 10 + 7 * e
        row = {"action": _stats(rng.normal(e, 1, (n, 4))), "image": _stats(rng.random((n, 3)))}
        row["image"] = {k: v if k == "count" else [[[c]] for c in v]
                        for k, v in row["image"].items()}  # fmt: skip
        q = np.sort(rng.normal(size=(3, 4)), 0).tolist()
        row["action"].update(q01=q[0], q50=q[1], q99=q[2])
        if e != 3:  # lerobot combines a feature over the episodes that have it
            row["late"] = _stats(rng.normal(size=(n, 1)))
        rows.append(row)
    lines = [json.dumps({"episode_index": e, "stats": r}) for e, r in enumerate(rows)]
    want = compute.aggregate_stats(
        [{k: {f: np.array(v) for f, v in s.items()} for k, s in r.items()} for r in rows]
    )
    got = combine_episodes(lines, "x")
    assert set(got) == set(want)
    for key, st in want.items():
        assert set(got[key]) == set(st), key
        for field, v in st.items():
            assert np.allclose(np.array(got[key][field]), v, rtol=1e-9, atol=1e-12), (key, field)


def test_a_v21_folder_is_checked_without_lerobot(tmp_path, capsys):
    rng = np.random.default_rng(2)
    root = _folder(tmp_path, _lines(_episodes(rng)))
    assert main(["check-demos", root, "--stats-only"]) == 0
    out = capsys.readouterr().out
    assert "v2.1" in out and "equal quantiles" not in out  # v2.1 stores none, so none were checked
    assert audit_path(root) == ("lerobot-v2.1", [])


def test_a_joint_still_in_the_whole_dataset_is_flagged_and_one_still_per_episode_is_not(tmp_path):
    rng = np.random.default_rng(3)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, found = audit_path(_folder(tmp_path / "a", _lines(_episodes(rng, "dataset"))))
    assert [(f["issue"], f["name"]) for f in found] == [("near_zero_std", "joint_2")]
    assert audit_path(_folder(tmp_path / "b", _lines(_episodes(rng, "episode"))))[1] == []


def _hub(monkeypatch, files):
    def fake(url, timeout):
        name = url.rsplit("/meta/", 1)[1]
        if name not in files:
            raise urllib.error.HTTPError(url, 404, "Entry not found", None, None)
        body = files[name]
        return io.BytesIO((body if isinstance(body, str) else json.dumps(body)).encode())

    monkeypatch.setattr(dataset_stats.urllib.request, "urlopen", fake)


def test_a_v21_hub_dataset_is_checked(monkeypatch, capsys):
    lines = _lines(_episodes(np.random.default_rng(4), "dataset"))
    _hub(monkeypatch, {"info.json": _info(), "episodes_stats.jsonl": "\n".join(lines)})
    assert main(["check-demos", "owner/old", "--stats-only", "--json"]) == 1
    got = json.loads(capsys.readouterr().out)
    assert got["format"] == "lerobot-v2.1" and got["findings"][0]["issue"] == "near_zero_std"
    assert action_bounds("owner/old")["from"] == "min/max"


def test_a_groot_dataset_with_no_stats_json_yet_uses_the_episodes(monkeypatch, tmp_path):
    # GR00T writes meta/stats.json itself the first time it loads a dataset
    eps = _episodes(np.random.default_rng(5), "dataset")
    lines = [json.dumps({"stats": {"action": _stats(x), "observation.state": _stats(x + 1)}})
             for x in eps]  # fmt: skip
    files = {"info.json": _info(), "modality.json": MODALITY}
    _hub(monkeypatch, {**files, "episodes_stats.jsonl": "\n".join(lines)})
    local = _folder(tmp_path, lines, modality=MODALITY)
    for root in ("owner/groot", local):
        fmt, found = audit_path(root)
        assert fmt == "groot-v2.1"
        assert [f["name"] for f in found] == ["action.single_arm[2]"]  # a still state is harmless
        assert len(action_bounds(root)["lo"]) == 6


def test_stats_json_wins_when_both_are_there(tmp_path):
    lines = _lines(_episodes(np.random.default_rng(6), "dataset"))
    fine = {"action": _stats(np.random.default_rng(0).normal(size=(50, 6)))}
    assert audit_path(_folder(tmp_path, lines, stats=fine)) == ("lerobot", [])


@pytest.mark.parametrize("body,says", [
    ('{"episode_index": 0, "stats": {"action": {"mean": [1], "std": [1], "count": [3]}}}\n{"epi',
     "line 2"),
    ('{"episode_index": 0}', "line 1"),
    ("", "no episodes"),
    ('{"stats": {"a": {"mean": [1, 2], "std": [1, 1], "count": [3]}}}\n'
     '{"stats": {"a": {"mean": [1], "std": [1], "count": [3]}}}', "line 2.*a mean"),
    ('{"stats": {"a": {"mean": [1], "std": [1]}}}', "line 1.*count"),
])  # fmt: skip
def test_a_broken_file_is_bad_input_and_names_the_line(tmp_path, capsys, body, says):
    root = _folder(tmp_path, [body])
    assert main(["check-demos", root, "--stats-only"]) == 2
    err = capsys.readouterr().err
    import re

    assert re.search(says, err) and "episodes_stats.jsonl" in err, err


def test_a_bookkeeping_column_with_no_std_is_passed_over(tmp_path):
    # a public dataset stores only min, max and mean for its index columns
    index = {"episode_index": {"min": [0], "max": [0], "mean": [0.0]}}
    lines = _lines(_episodes(np.random.default_rng(7)), **index)
    assert audit_path(_folder(tmp_path, lines)) == ("lerobot-v2.1", [])


def test_a_download_cut_at_a_line_end_is_not_a_shorter_dataset(monkeypatch, capsys):
    # http.client hands out a cut body line by line without a word; only read() notices
    import http.client

    lines = _lines(_episodes(np.random.default_rng(8)))

    class Cut(io.BytesIO):
        def read(self, *a):
            raise http.client.IncompleteRead(b"", 10)

    def fake(url, timeout):
        name = url.rsplit("/meta/", 1)[1]
        if name == "info.json":
            return io.BytesIO(json.dumps(_info()).encode())
        if name == "episodes_stats.jsonl":
            return Cut("\n".join(lines[:3]).encode() + b"\n")
        raise urllib.error.HTTPError(url, 404, "Entry not found", None, None)

    monkeypatch.setattr(dataset_stats.urllib.request, "urlopen", fake)
    assert main(["check-demos", "owner/old", "--stats-only"]) == 2
    assert "episodes_stats.jsonl" in capsys.readouterr().err


def test_a_negative_std_is_refused_not_squared_away(tmp_path, capsys):
    row = {"mean": [0.0], "std": [-0.5], "min": [-1.0], "max": [1.0], "count": [9]}
    lines = [json.dumps({"stats": {"action": row}})] * 2
    assert main(["check-demos", _folder(tmp_path, lines, _info(dims=1)), "--stats-only"]) == 2
    err = capsys.readouterr().err
    assert "line 1" in err and "negative" in err


def test_stats_for_only_some_episodes_are_not_called_clean(monkeypatch, tmp_path):
    lines = _lines(_episodes(np.random.default_rng(9)))
    info = _info(total_episodes=12)
    _hub(monkeypatch, {"info.json": info, "episodes_stats.jsonl": "\n".join(lines)})
    for root in ("owner/old", _folder(tmp_path, lines, info)):
        (f,) = audit_path(root)[1]
        assert f["issue"] == "partial_stats" and "5 of the 12 episodes" in f["text"]
