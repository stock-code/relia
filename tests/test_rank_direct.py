"""relia rank reads evaluation outputs directly, as compare, gate and report do."""

import json

from test_direct_inputs import _aggregate, _csv, _inspect, _lerobot

from relia.cli import main


def _rank(capsys, *paths):
    rc = main(["rank", *map(str, paths), "--json"])
    return rc, json.loads(capsys.readouterr().out)


def test_rank_reads_three_lerobot_eval_folders(tmp_path, capsys):
    a = _lerobot(tmp_path / "ckpt20k", [True] * 5 + [False] * 25)
    b = _lerobot(tmp_path / "ckpt40k", [True] * 15 + [False] * 15)
    c = _lerobot(tmp_path / "ckpt60k", [True] * 28 + [False] * 2)
    rc, d = _rank(capsys, a, b, c)
    assert rc == 0
    assert [r["policy"] for r in d["rows"]] == ["ckpt60k", "ckpt40k", "ckpt20k"]
    assert d["rows"][0]["n"] == 30 and d["paired"]


def test_rank_reads_inspect_logs_aggregates_and_per_episode_csvs(tmp_path, capsys):
    logs = [_inspect(tmp_path / f"run_{k}.json", [1.0] * k + [0.0] * (20 - k)) for k in (4, 10, 18)]
    assert _rank(capsys, *logs)[1]["rows"][0]["policy"] == "run_18"
    aggs = [_aggregate(tmp_path / f"p{k}_aggregate.json", [True] * k + [False] * (20 - k))
            for k in (3, 12)]  # fmt: skip
    assert _rank(capsys, *aggs)[0] == 0
    csvs = [_csv(tmp_path / f"c{k}.csv", [True] * k + [False] * (12 - k)) for k in (2, 6, 11)]
    rc, d = _rank(capsys, *csvs)
    assert rc == 0 and d["rows"][0]["policy"] == "c11"


def test_assumed_seeds_are_said_in_the_text_output(tmp_path, capsys):
    a = _lerobot(tmp_path / "a", [True] * 10)
    b = _lerobot(tmp_path / "b", [False] * 10)
    assert main(["rank", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "episode order" in out and "Resampled by shared slots (paired)." not in out


def test_multi_policy_csv_mode_is_unchanged(tmp_path, capsys):
    f = tmp_path / "scores.csv"
    f.write_text("policy,score\n" + "".join(f"{p},{s}\n" for p in "ab" for s in (0, 1, 1)))
    rc, d = _rank(capsys, f, "--policy-col", "policy", "--score-col", "score")
    assert rc == 0 and {r["policy"] for r in d["rows"]} == {"a", "b"}
    assert main(["rank", str(f), "--policy-col", "policy", "--json"]) == 2  # half the pair


def test_bad_or_empty_input_is_exit_2_with_json(tmp_path, capsys):
    good = _csv(tmp_path / "good.csv", [True] * 5)
    odd = tmp_path / "odd.json"
    odd.write_text('{"x": 1}')
    empty = tmp_path / "empty.csv"
    empty.write_text("seed,success\n")
    for bad in (odd, empty, tmp_path / "nope"):
        rc, d = _rank(capsys, good, bad)
        assert rc == 2 and d["verdict"] == "error", bad
