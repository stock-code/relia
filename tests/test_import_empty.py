"""Guard: every `relia import` reader refuses a file with no episodes (exit 2 with a reason),
never "imported 0" with exit 0. Add each new reader's empty file here."""

import json

import pytest

from relia.cli import main

EMPTY = {
    "eval_info.json": json.dumps({"per_task": [], "overall": {}}),
    "per_episode_eval_info.json": json.dumps({"per_episode": []}),
    "episodes.csv": "task,seed,success\n",
    "inspect.json": json.dumps({"eval": {"task": "t"}, "samples": []}),
    "bench_aggregate.json": json.dumps({"benchmark": "b", "tasks": []}),
}


@pytest.mark.parametrize("name", sorted(EMPTY))
def test_an_empty_file_is_not_imported(tmp_path, capsys, name):
    path = tmp_path / name.replace("per_episode_", "")
    path.write_text(EMPTY[name])
    args = ["import", str(path), "--name", "r", "--out", str(tmp_path / "out")]
    assert main([*args, "--policy", "p", "--env", "libero"]) == 2
    assert "Not imported" in capsys.readouterr().out
    assert not (tmp_path / "out" / "episodes.jsonl").exists()
