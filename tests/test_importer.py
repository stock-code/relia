"""Importing lerobot-eval output, so relia's comparisons and gate work on any benchmark it runs.

Why: nearly all public complaints about policy evaluation are on LIBERO, which relia's own
runner does not support. lerobot-eval runs it; relia should judge its output.
"""

import json

import pytest

from relia.cli import main
from relia.core import store
from relia.core.importer import import_eval
from relia.core.report import pair


def _eval_dir(tmp_path, name, tasks, instruction=None):
    """A lerobot-eval output folder (lerobot 0.7: `per_task`, no per-episode seeds)."""
    d = tmp_path / name
    d.mkdir()
    per_task = [
        {
            "task_group": group,
            "task_id": tid,
            "metrics": {
                "sum_rewards": [float(s) * 10 for s in successes],
                "max_rewards": [float(s) * 4 for s in successes],
                "successes": successes,
                "video_paths": [],
            },
            "n_episodes": len(successes),
        }
        for group, tid, successes in tasks
    ]
    (d / "eval_info.json").write_text(json.dumps({"per_task": per_task, "overall": {}}))
    if instruction is not None:
        groups = {f"{g}_{t}": instruction for g, t, _ in tasks}
        (d / "task_descriptions.json").write_text(json.dumps(groups))
    return d


def test_one_task_becomes_one_row_per_episode_with_lerobot_eval_seeds(tmp_path):
    d = _eval_dir(tmp_path, "a", [("AlohaTransferCube-v0", 0, [False, True, False])])
    eps = import_eval(d, run="smolvla", policy="user/smolvla", env="aloha", start_seed=1000)
    assert [(e.task, e.seed, e.success) for e in eps] == [
        ("AlohaTransferCube-v0", 1000, False),
        ("AlohaTransferCube-v0", 1001, True),
        ("AlohaTransferCube-v0", 1002, False),
    ]
    e = eps[0]
    assert (e.run, e.policy, e.env, e.cell) == (
        "smolvla",
        "user/smolvla",
        "aloha",
        ("baseline", 0.0),
    )
    assert e.label is None and e.params["max_reward"] == 0.0
    assert e.setup["source"] == "lerobot-eval"


def test_a_suite_keeps_its_tasks_apart_and_pairs_task_by_task(tmp_path):
    # LIBERO runs every task of a suite on the same seeds; pairing on seed alone would mix tasks.
    tasks_a = [("libero_spatial", 0, [True, False]), ("libero_spatial", 1, [False, False])]
    tasks_b = [("libero_spatial", 0, [True, True]), ("libero_spatial", 1, [True, False])]
    a = import_eval(_eval_dir(tmp_path, "a", tasks_a), "a", "pa", "libero", 1000)
    b = import_eval(_eval_dir(tmp_path, "b", tasks_b), "b", "pb", "libero", 1000)
    assert {e.task for e in a} == {"libero_spatial:0", "libero_spatial:1"}
    oa, ob, paired = pair(a, b)
    assert paired and len(oa) == 4
    assert sorted(zip(oa, ob, strict=True)) == sorted(
        [(True, True), (False, True), (False, True), (False, False)]
    )


def test_older_output_with_per_episode_seeds_uses_them(tmp_path):
    d = tmp_path / "old"
    d.mkdir()
    eps = [
        {"episode_ix": i, "sum_reward": 0, "max_reward": 0, "success": i == 1, "seed": 7 + i}
        for i in range(2)
    ]
    (d / "eval_info.json").write_text(json.dumps({"per_episode": eps, "aggregated": {}}))
    rows = import_eval(d, "old", "p", "pusht", start_seed=None, task="PushT-v0")
    assert [(r.task, r.seed, r.success) for r in rows] == [
        ("PushT-v0", 7, False),
        ("PushT-v0", 8, True),
    ]


def test_seeds_are_required_when_the_file_has_none(tmp_path):
    d = _eval_dir(tmp_path, "a", [("PushT-v0", 0, [True])])
    with pytest.raises(ValueError, match="--seed"):
        import_eval(d, "a", "p", "pusht", start_seed=None)


def test_the_instruction_is_recorded_and_a_gym_id_prompt_is_flagged(tmp_path):
    # lerobot #5373: VLAs on ALOHA were sent the gym id as their prompt and scored 0.
    d = _eval_dir(tmp_path, "a", [("AlohaTransferCube-v0", 0, [False])], "AlohaTransferCube-v0")
    eps = import_eval(d, "a", "p", "aloha", 1000)
    assert eps[0].setup["instruction"] == "AlohaTransferCube-v0"
    with pytest.raises(ValueError, match="gym id"):
        import_eval(d, "a", "p", "aloha", 1000, policy_type="smolvla")


def test_cli_import_then_compare(tmp_path, capsys):
    base = _eval_dir(tmp_path, "base", [("AlohaTransferCube-v0", 0, [False] * 40)])
    fixed = _eval_dir(tmp_path, "fixed", [("AlohaTransferCube-v0", 0, [True] * 30 + [False] * 10)])
    for name, d in [("before", base), ("after", fixed)]:
        argv = ["import", str(d), "--name", name, "--policy", "p", "--env", "aloha"]
        assert main([*argv, "--out", str(tmp_path / "runs" / name)]) == 0
    out = capsys.readouterr().out
    assert "40 episodes" in out and "1 task" in out
    a = tmp_path / "runs" / "before" / "episodes.jsonl"
    b = tmp_path / "runs" / "after" / "episodes.jsonl"
    assert len(store.read(a)) == 40
    assert main(["compare", str(a), str(b)]) == 0
    assert "better" in capsys.readouterr().out


def test_cli_refuses_to_overwrite_stored_rows(tmp_path):
    d = _eval_dir(tmp_path, "a", [("PushT-v0", 0, [True])])
    argv = [
        "import",
        str(d),
        "--name",
        "a",
        "--policy",
        "p",
        "--env",
        "pusht",
        "--out",
        str(tmp_path / "r"),
    ]
    assert main(argv) == 0
    assert main(argv) == 2


def test_report_says_imported_failures_are_not_labelled(tmp_path):
    # The first real import read "Labels come from the simulator's contact checks" and "Most common
    # failure: unlabelled": both untrue for rows with no reward trace.
    from relia.core.report import write_report

    d = _eval_dir(tmp_path, "a", [("AlohaTransferCube-v0", 0, [True] + [False] * 9)])
    f = tmp_path / "runs" / "a" / "episodes.jsonl"
    store.append(f, import_eval(d, "a", "p", "aloha", 1000))
    out = tmp_path / "r.html"
    write_report([f], out)
    html = out.read_text()
    assert "Labels come from" not in html and "Most common failure" not in html
    assert "imported from lerobot-eval" in html
    assert "10 rows were imported from lerobot-eval" in html


def test_verify_refuses_imported_rows(tmp_path, capsys):
    d = _eval_dir(tmp_path, "a", [("PushT-v0", 0, [True])])
    out = tmp_path / "r"
    assert (
        main(
            ["import", str(d), "--name", "a", "--policy", "p", "--env", "pusht", "--out", str(out)]
        )
        == 0
    )
    assert main(["verify", str(out / "episodes.jsonl")]) == 2
    assert "imported from lerobot-eval" in capsys.readouterr().out


def test_a_suite_task_keeps_its_id_even_when_run_alone(tmp_path):
    # Found on the first real LIBERO file (2026-11-16): `--env.task_ids=[0]` gave the task name
    # "libero_object", while a full-suite run names it "libero_object:0", so the two would not pair.
    alone = import_eval(
        _eval_dir(tmp_path, "a", [("libero_object", 0, [True])]), "a", "p", "libero"
    )
    assert alone[0].task == "libero_object:0"
    # relia's own envs keep their gym ids, so imports pair with `relia run` rows.
    aloha = import_eval(
        _eval_dir(tmp_path, "b", [("AlohaTransferCube-v0", 0, [True])]), "b", "p", "aloha"
    )
    assert aloha[0].task == "AlohaTransferCube-v0"


def test_append_adds_a_chunk_with_new_seeds_and_refuses_repeats(tmp_path, capsys):
    out = tmp_path / "r"
    c1 = _eval_dir(tmp_path, "c1", [("libero_object", 0, [True, False])])
    c2 = _eval_dir(tmp_path, "c2", [("libero_object", 0, [False, False])])
    base = ["--name", "a", "--policy", "p", "--env", "libero", "--out", str(out)]
    assert main(["import", str(c1), *base]) == 0
    assert main(["import", str(c2), *base, "--seed", "1002", "--append"]) == 0
    rows = store.read(out / "episodes.jsonl")
    assert [r.seed for r in rows] == [1000, 1001, 1002, 1003]
    assert main(["import", str(c2), *base, "--seed", "1002", "--append"]) == 2
    assert "already" in capsys.readouterr().out
    assert len(store.read(out / "episodes.jsonl")) == 4


def test_sequential_walks_a_suite_in_seed_order_like_a_live_race(tmp_path, capsys):
    # A live race adds each seed across all tasks; walking task by task would replay a different
    # race. Task 0 differs from the first seed on; task 1 shows no difference.
    n = 30
    a_tasks = [("libero_object", 0, [False] * n), ("libero_object", 1, [True] * n)]
    b_tasks = [("libero_object", 0, [True] * n), ("libero_object", 1, [True] * n)]
    for name, tasks in [("a", a_tasks), ("b", b_tasks)]:
        d = _eval_dir(tmp_path, name, tasks)
        argv = ["import", str(d), "--name", name, "--policy", "p", "--env", "libero"]
        main([*argv, "--out", str(tmp_path / "r" / name)])
    capsys.readouterr()
    a, b = (str(tmp_path / "r" / x / "episodes.jsonl") for x in "ab")
    main(["compare", "--sequential", a, b])
    out = capsys.readouterr().out
    # In seed order the discordant pairs arrive one per two pairs, so the stop is later than the
    # 10 pairs a task-by-task walk would need.
    assert "b is better than a after 20 paired episodes" in out


def test_report_says_where_a_sequential_test_would_have_stopped(tmp_path):
    from relia.core.report import write_report

    n = 40
    files = []
    for name, ok in [("a", [False] * n), ("b", [True] * n)]:
        d = _eval_dir(tmp_path, name, [("libero_object", 0, ok)])
        f = tmp_path / "runs" / name / "episodes.jsonl"
        store.append(f, import_eval(d, name, "p", "libero", 1000))
        files.append(f)
    out = tmp_path / "r.html"
    write_report(files, out)
    assert "a sequential test would have decided after 10 of 40 paired episodes" in out.read_text()


def _suite(tmp_path, name, per_task):
    d = _eval_dir(tmp_path, name, [("libero_object", t, ok) for t, ok in enumerate(per_task)])
    f = tmp_path / "runs" / name / "episodes.jsonl"
    store.append(f, import_eval(d, name, "p", "libero", 1000))
    return f


def test_by_task_shows_which_tasks_a_change_hurt_with_corrected_intervals(tmp_path):
    # Found on the LIBERO run (2026-11-17): the suite-wide +20 points hid tasks with no effect.
    from relia.core.report import per_task_verdicts

    a = _suite(tmp_path, "a", [[False] * 40, [True] * 40])
    b = _suite(tmp_path, "b", [[True] * 40, [True] * 40])
    rows = per_task_verdicts(store.read(a), store.read(b))
    assert [(r.task, r.verdict) for r in rows] == [
        ("libero_object:0", "B better"),
        ("libero_object:1", "can't tell"),
    ]
    assert rows[0].n == 40 and rows[0].lo > 0.8  # Bonferroni over 2 tasks, still clear


def test_compare_by_task_prints_a_row_per_task(tmp_path, capsys):
    a = _suite(tmp_path, "a", [[False] * 20, [True] * 20])
    b = _suite(tmp_path, "b", [[True] * 20, [True] * 20])
    assert main(["compare", "--by-task", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "libero_object:0" in out and "libero_object:1" in out and "2 tasks" in out


def test_report_has_a_by_task_table_for_suites_only(tmp_path):
    from relia.core.report import write_report

    a = _suite(tmp_path, "a", [[False] * 20, [True] * 20])
    b = _suite(tmp_path, "b", [[True] * 20, [True] * 20])
    out = tmp_path / "r.html"
    write_report([a, b], out)
    assert "By task" in out.read_text()
    one = _suite(tmp_path, "c", [[True] * 20])
    two = _suite(tmp_path, "d", [[False] * 20])
    write_report([one, two], out)
    assert "By task" not in out.read_text()


def test_libero_rows_record_their_starting_state_and_compare_clusters_on_repeats(tmp_path, capsys):
    # lerobot-eval's LIBERO gives episode i of a task starting state i (of 50) whatever --seed is,
    # so a second chunk with new seeds replays the same starting states (found 2026-11-18).
    out = tmp_path / "r"
    for name, ok in (("a", [False, True, True, True]), ("b", [True, True, True, True])):
        base = ["--name", name, "--policy", "p", "--env", "libero", "--out", str(out / name)]
        for i, seed in enumerate(range(1000, 1400, 4)):
            c = _eval_dir(tmp_path, f"{name}{i}", [("libero_object", 0, ok)])
            assert (
                main(["import", str(c), *base, "--seed", str(seed), *(["--append"] if i else [])])
                == 0
            )
    rows = store.read(out / "a" / "episodes.jsonl")
    assert [r.params["start"] for r in rows[:8]] == [0, 1, 2, 3, 0, 1, 2, 3]
    capsys.readouterr()
    assert (
        main(["compare", str(out / "a" / "episodes.jsonl"), str(out / "b" / "episodes.jsonl")]) == 0
    )
    assert "replay 4 starting states" in capsys.readouterr().out


def test_starting_state_wraps_at_libero_s_50_and_other_envs_record_none(tmp_path):
    d = _eval_dir(tmp_path, "big", [("libero_object", 0, [True] * 60)])
    rows = import_eval(d, "a", "p", "libero", 1000)
    assert rows[49].params["start"] == 49 and rows[50].params["start"] == 0
    d = _eval_dir(tmp_path, "aloha", [("AlohaInsertion-v0", 0, [True, False])])
    assert "start" not in import_eval(d, "a", "p", "aloha", 1000)[0].params


def test_sequential_replay_uses_only_pairs_before_a_starting_state_repeats(tmp_path, capsys):
    out = tmp_path / "r"
    for name, ok in (("a", [False, True] * 5), ("b", [True, True] * 5)):
        base = ["--name", name, "--policy", "p", "--env", "libero", "--out", str(out / name)]
        for i, seed in enumerate((1000, 1010, 1020)):
            c = _eval_dir(tmp_path, f"{name}{i}", [("libero_object", 0, ok)])
            assert (
                main(["import", str(c), *base, "--seed", str(seed), *(["--append"] if i else [])])
                == 0
            )
    capsys.readouterr()
    a, b = (str(out / x / "episodes.jsonl") for x in "ab")
    assert main(["compare", "--sequential", a, b]) == 0
    text = capsys.readouterr().out
    assert "Can't tell yet" in text and "10 of the 30 pairs" in text


def test_the_report_verdict_counts_repeated_starting_states(tmp_path):
    from relia.core.report import write_report

    out = tmp_path / "r"
    for name, ok in (("a", [False, True, True, True]), ("b", [True, True, True, True])):
        for i, seed in enumerate(range(1000, 1400, 4)):
            c = _eval_dir(tmp_path, f"{name}{i}", [("libero_object", 0, ok)])
            rows = import_eval(c, name, "p", "libero", seed)
            store.append(out / name / "episodes.jsonl", rows)
    html = write_report(
        [out / "a" / "episodes.jsonl", out / "b" / "episodes.jsonl"], tmp_path / "report.html"
    ).read_text()
    assert "replay 4 starting states" in html


def test_lerobot_0_7_1_per_episode_seeds_are_used_as_recorded(tmp_path):
    """lerobot 0.7.1 (#5424) records each episode's seed in per_task[k].metrics.per_episode.
    Those are the seeds that ran, so they win over the rebuilt `--seed + i`."""
    d = _eval_dir(tmp_path, "a", [("PushT-v0", 0, [True, False, True])])
    info = json.loads((d / "eval_info.json").read_text())
    m = info["per_task"][0]["metrics"]
    m["per_episode"] = [
        {"seed": s, "success": ok, "sum_reward": 1.0, "max_reward": 1.0}
        for s, ok in zip([7, 42, 9], m["successes"], strict=True)
    ]
    (d / "eval_info.json").write_text(json.dumps(info))
    eps = import_eval(d, "a", "p", "pusht", start_seed=1000)
    assert [e.seed for e in eps] == [7, 42, 9]
    assert [e.success for e in eps] == [True, False, True]
    # and a file without them (0.7.0 and earlier) still rebuilds them from --seed
    old = _eval_dir(tmp_path, "b", [("PushT-v0", 0, [True, False])])
    assert [e.seed for e in import_eval(old, "b", "p", "pusht", start_seed=1000)] == [1000, 1001]


def test_per_episode_seeds_that_do_not_match_the_episode_count_are_refused(tmp_path):
    d = _eval_dir(tmp_path, "a", [("PushT-v0", 0, [True, False])])
    info = json.loads((d / "eval_info.json").read_text())
    info["per_task"][0]["metrics"]["per_episode"] = [{"seed": 1, "success": True}]
    (d / "eval_info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="differ in length"):
        import_eval(d, "a", "p", "pusht", start_seed=1000)
