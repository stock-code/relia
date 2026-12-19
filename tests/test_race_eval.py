"""`relia race-eval`: run two lerobot-eval commands on the same seeds, chunk by chunk, until the
paired test decides. A fake lerobot-eval stands in for the real one."""

import json
import sys

import pytest

from relia.cli import main
from relia.core import store
from relia.races.race_eval import eval_runner

FAKE = r"""
import json, sys
from pathlib import Path
args = dict(a.split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
seed, n, out = int(args["--seed"]), int(args["--eval.n_episodes"]), Path(args["--output_dir"])
good = args.get("--policy.n_action_steps") == "10"
per_task = []
for tid in range(2):
    ok = [((seed + i) % 5 != 0) if good else ((seed + i) % 2 == 0) for i in range(n)]
    per_task.append({"task_group": "libero_object", "task_id": tid,
                     "metrics": {"successes": ok, "max_rewards": [float(x) for x in ok],
                                 "sum_rewards": [float(x) for x in ok], "video_paths": []}})
out.mkdir(parents=True)
(out / "eval_info.json").write_text(json.dumps({"per_task": per_task}))
(out / "task_descriptions.json").write_text(json.dumps(
    {f"libero_object_{t}": "pick up the soup" for t in range(2)}))
"""


@pytest.fixture(autouse=True)
def no_hub(monkeypatch):
    """Keep tests off the network: the pre-flight check can't read the fake policy's config."""
    from relia.checks import preflight

    def offline(path):
        raise OSError("offline in tests")

    monkeypatch.setattr(preflight, "load_config", offline)


@pytest.fixture
def fake(tmp_path):
    f = tmp_path / "fake_eval.py"
    f.write_text(FAKE)
    return [sys.executable, str(f), "--policy.path=user/smolvla_libero", "--env.type=libero"]


def test_runner_runs_one_chunk_and_imports_it(tmp_path, fake):
    run = eval_runner([*fake, "--policy.n_action_steps=10"], "a", "libero", tmp_path / "w")
    eps = run([1000, 1001, 1002])
    assert [(e.task, e.seed) for e in eps] == [
        ("libero_object:0", 1000), ("libero_object:1", 1000), ("libero_object:0", 1001),
        ("libero_object:1", 1001), ("libero_object:0", 1002), ("libero_object:1", 1002),
    ]  # fmt: skip
    assert eps[0].policy == "user/smolvla_libero" and eps[0].run == "a"


@pytest.mark.parametrize("flag", ["--seed=7", "--eval.n_episodes=5", "--output_dir=x"])
def test_runner_refuses_flags_the_race_sets(tmp_path, fake, flag):
    with pytest.raises(ValueError, match="race-eval sets"):
        eval_runner([*fake, flag], "a", "libero", tmp_path)


def test_a_failed_chunk_stops_with_the_log(tmp_path):
    run = eval_runner(
        [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"], "a", "x", tmp_path
    )
    with pytest.raises(RuntimeError, match="exit 3"):
        run([1000])


def test_cli_race_eval_stops_when_decided(tmp_path, fake, capsys):
    argv = [
        "race-eval",
        "--a", " ".join([*fake, "--policy.n_action_steps=50"]),
        "--b", " ".join([*fake, "--policy.n_action_steps=10"]),
        "--name-a", "steps50", "--name-b", "steps10", "--env", "libero",
        "--chunk", "50", "--max", "200", "--out", str(tmp_path / "race"),
    ]  # fmt: skip
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "steps10 is better than steps50" in out
    rows = store.read(tmp_path / "race" / "steps10" / "episodes.jsonl")
    assert len(rows) < 400  # stopped before the budget (200 seeds x 2 tasks)
    assert len(rows) == len(store.read(tmp_path / "race" / "steps50" / "episodes.jsonl"))
    info = json.loads((tmp_path / "race" / "race.json").read_text())
    assert info["decision"] == "B better" and info["episodes_per_policy"] == len(rows)


def test_race_eval_checks_both_commands_first(tmp_path, fake, capsys, monkeypatch):
    # Both sides of tonight's LIBERO race carried the 360 vs 256 px trap; a race should say so
    # before spending hours, and --strict should refuse to start.
    from relia.checks import preflight

    cfg = {"type": "smolvla", "chunk_size": 50, "n_action_steps": 50,
           "input_features": {"observation.images.image": {"shape": [3, 256, 256]}}}  # fmt: skip
    monkeypatch.setattr(preflight, "load_config", lambda path: cfg)
    argv = [
        "race-eval", "--a", " ".join([*fake, "--policy.n_action_steps=50"]),
        "--b", " ".join([*fake, "--policy.n_action_steps=10"]), "--env", "libero",
        "--chunk", "10", "--max", "20", "--out", str(tmp_path / "race"),
    ]  # fmt: skip
    assert main([*argv, "--strict"]) == 2
    out = capsys.readouterr().out
    assert "a: " in out and "#5185" in out and not (tmp_path / "race" / "a").exists()
    assert main(argv) == 0
    assert "#5185" in capsys.readouterr().out


def test_a_libero_race_in_small_chunks_stops_once_chunks_replay_starting_states(
    tmp_path, fake, capsys
):
    # Each lerobot-eval call starts LIBERO at starting state 0 (found 2026-11-18), so a second
    # chunk of 10 replays the first; the race says so instead of counting the replays.
    argv = [
        "race-eval",
        "--a", " ".join([*fake, "--policy.n_action_steps=50"]),
        "--b", " ".join([*fake, "--policy.n_action_steps=10"]),
        "--name-a", "steps50", "--name-b", "steps10", "--env", "libero",
        "--chunk", "10", "--max", "200", "--out", str(tmp_path / "race"),
    ]  # fmt: skip
    assert main(argv) == 0
    out = capsys.readouterr().out
    rows = store.read(tmp_path / "race" / "steps10" / "episodes.jsonl")
    assert len(rows) == 40  # two chunks of 10 seeds x 2 tasks, then it stopped
    assert "replay starting states" in out


def test_the_stored_policy_name_reads_a_space_separated_policy_path():
    from relia.races.race_eval import _policy

    cmd = ["lerobot-eval", "--policy.path", "user/smolvla_libero"]
    assert _policy(cmd) == "user/smolvla_libero"
    assert _policy(["lerobot-eval", "--env.type=libero"]) == "unknown"


def test_a_bad_flag_value_stops_the_race_before_it_starts(tmp_path, fake, capsys, monkeypatch):
    from relia.checks import preflight

    monkeypatch.setattr(preflight, "load_config", lambda path: {"type": "smolvla"})
    argv = [
        "race-eval", "--a", " ".join([*fake, "--policy.n_action_steps=abc"]),
        "--b", " ".join(fake), "--env", "libero",
        "--chunk", "10", "--max", "20", "--out", str(tmp_path / "race"),
    ]  # fmt: skip
    assert main(argv) == 2
    assert "policy.n_action_steps" in capsys.readouterr().out
    assert not (tmp_path / "race" / "a").exists()
