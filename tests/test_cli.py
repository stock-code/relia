"""Tester's checks on the command line: report and compare work on stored rows alone."""

from test_report import make_run

from relia.cli import main


def test_report_command_builds_the_page_and_is_repeatable(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "act", 0.7, [("brightness", 1.0, 0.2)])
    fb, _ = make_run(tmp_path, "act_replan50", 0.9, [("brightness", 1.0, 0.5)], seed=1)
    out = tmp_path / "r.html"
    args = ["report", str(fa), str(fb), "--out", str(out), "--published", "act=0.83"]
    assert main(args) == 0
    first = out.read_text()
    assert main(args) == 0
    assert out.read_text() == first  # same rows, same report, byte for byte
    assert "report ->" in capsys.readouterr().out


def test_compare_command_prints_a_verdict(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "act", 0.6, [])
    fb, _ = make_run(tmp_path, "act_replan50", 0.95, [], seed=1)
    assert main(["compare", str(fa), str(fb)]) == 0
    assert capsys.readouterr().out.startswith("act_replan50 is better than act")


def test_compare_sequential_says_where_it_would_have_stopped(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "act", 0.6, [])
    fb, _ = make_run(tmp_path, "act_replan50", 0.95, [], seed=1)
    assert main(["compare", str(fa), str(fb), "--sequential"]) == 0
    out = capsys.readouterr().out
    assert "act_replan50 is better than act after" in out and "paired episodes" in out


def test_compare_says_it_paired_on_shared_seeds(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "act", 0.6, [])
    fb, _ = make_run(tmp_path, "act_replan50", 0.95, [], seed=1)
    assert main(["compare", str(fa), str(fb)]) == 0
    assert "Paired on the 200 seeds both runs share" in capsys.readouterr().out


def test_compare_says_when_it_could_not_pair(tmp_path, capsys):
    # Found on LIBERO: a 200-episode run against an 800-episode one share only 200 seeds, and
    # compare silently fell back to independent samples with the same-looking sentence.
    fa, _ = make_run(tmp_path, "act", 0.6, [], n=200)
    fb, _ = make_run(tmp_path, "act_replan50", 0.95, [], n=800, seed=1)
    assert main(["compare", str(fa), str(fb)]) == 0
    out = capsys.readouterr().out
    assert "Not paired: the runs share 200 of 800 seeds" in out and "--shared" in out


def test_compare_shared_pairs_on_the_overlap(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "act", 0.6, [], n=200)
    fb, _ = make_run(tmp_path, "act_replan50", 0.95, [], n=800, seed=1)
    assert main(["compare", str(fa), str(fb), "--shared"]) == 0
    assert "Paired on the 200 seeds both runs share" in capsys.readouterr().out


def test_compare_names_the_cells_when_the_chosen_one_is_empty(tmp_path, capsys):
    # Found on so101-sim stress races: rows only at camera_shift 0.5, compare run without
    # --axis looked in the baseline cell, found nothing and died with ZeroDivisionError.
    fa, _ = make_run(tmp_path, "act", 0.6, [("camera_shift", 0.5, 0.3)], n=0)
    fb, _ = make_run(tmp_path, "aug", 0.9, [("camera_shift", 0.5, 0.9)], n=0, seed=1)
    assert main(["compare", str(fa), str(fb)]) == 2
    out = capsys.readouterr().out
    assert "no rows at baseline" in out and "--axis camera_shift --severity 0.5" in out


def test_rank_command_on_a_csv(tmp_path, capsys):
    p = tmp_path / "runs.csv"
    rows = [f"{m},t,{int(i < k)}" for m, k in (("a", 18), ("b", 10), ("c", 9)) for i in range(20)]
    p.write_text("model,task,score\n" + "\n".join(rows) + "\n")
    assert main(["rank", str(p), "--policy-col", "model", "--score-col", "score"]) == 0
    out = capsys.readouterr().out
    assert "Clearly ahead of the next one: 1 of 2" in out
    assert "assumes they are independent" in out


def test_rank_command_on_relia_runs(tmp_path, capsys):
    runs = [make_run(tmp_path, n, r, [])[0] for n, r in (("a", 0.9), ("b", 0.5), ("c", 0.2))]
    assert main(["rank", *map(str, runs)]) == 0
    assert "paired" in capsys.readouterr().out


def _held(tmp_path, name):
    f = tmp_path / "out" / name / "episodes.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text('{"held": true}\n')
    return f


def test_pick_refuses_an_out_folder_that_already_holds_rows(tmp_path, capsys, monkeypatch):
    # pick appended to existing rows on a rerun into the same --out: duplicate seeds that
    # compare, gate and report then counted twice. It must stop before loading anything.
    import relia.sim.run

    monkeypatch.setattr(
        relia.sim.run, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError)
    )
    f = _held(tmp_path, "b")
    args = ["pick", "--policy", "x/a", "--policy", "x/b", "--env", "pusht", "--task", "t",
            "--out", str(tmp_path / "out")]  # fmt: skip
    assert main(args) == 2
    assert "already holds rows" in capsys.readouterr().out
    assert f.read_text() == '{"held": true}\n'


def test_race_refuses_an_out_folder_that_already_holds_rows(tmp_path, capsys, monkeypatch):
    import relia.sim.run

    monkeypatch.setattr(
        relia.sim.run, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError)
    )
    f = _held(tmp_path, "a")
    args = ["race", "--a", "x/a", "--b", "x/b", "--env", "pusht", "--task", "t",
            "--out", str(tmp_path / "out")]  # fmt: skip
    assert main(args) == 2
    assert "already holds rows" in capsys.readouterr().out
    assert f.read_text() == '{"held": true}\n'


def test_pick_on_so101_sim_disconnects_the_sim_even_when_pick_fails(tmp_path, monkeypatch):
    import pytest

    import relia.cli
    import relia.races.pick

    class Bot:
        closed = 0

        def disconnect(self):
            Bot.closed += 1

    monkeypatch.setattr(relia.cli, "_so101_sim_runners", lambda args, names: ({}, Bot()))
    args = ["pick", "--policy", "x/a", "--policy", "x/b", "--env", "so101-sim", "--task", "t"]

    class R:
        sentence, survivors = "ok", ["a"]

    monkeypatch.setattr(relia.races.pick, "pick", lambda *a, **k: R())
    assert main([*args, "--out", str(tmp_path / "o1")]) == 0
    assert Bot.closed == 1

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(relia.races.pick, "pick", boom)
    with pytest.raises(KeyboardInterrupt):
        main([*args, "--out", str(tmp_path / "o2")])
    assert Bot.closed == 2


def test_sim_demos_other_grip_must_be_a_share(capsys, monkeypatch):
    import pytest

    import relia.sim.so101_demo

    def never(*a, **k):  # the share is refused before anything is recorded
        raise AssertionError("recorded demos with a bad --other-grip")

    monkeypatch.setattr(relia.sim.so101_demo, "record_dataset", never)
    for bad in ("30", "-0.1"):
        with pytest.raises(SystemExit):
            main(["sim-demos", "--out", "x", "--other-grip", bad])
    assert "between 0 and 1" in capsys.readouterr().err


def test_sim_demos_says_how_many_kept_demos_took_the_other_grip(capsys, monkeypatch):
    import relia.sim.so101_demo

    def recorded(root, n, *a, other_grip=0.0, **k):  # other-grip attempts fail more often
        return relia.sim.so101_demo.Recorded(kept=n, tried=n + 7, other=24)

    monkeypatch.setattr(relia.sim.so101_demo, "record_dataset", recorded)
    assert main(["sim-demos", "--out", "x", "--n", "100", "--other-grip", "0.3"]) == 0
    out = capsys.readouterr().out
    assert "100 scripted picks kept of 107 tried" in out
    assert "24 of the 100 (24%) grip the other face (asked for 30%)" in out


def test_race_real_demos_works_with_the_simulated_arm_but_not_others(capsys):
    import pytest

    for robot in ("fake", "sim"):
        with pytest.raises(SystemExit) as e:
            main(["race-real", "--a", "x", "--b", "y", "--task", "t", "--out", "o",
                  "--robot", robot, "--demos", "owner/name"])  # fmt: skip
        assert "so101" in str(e.value)


def test_the_real_arm_camera_gets_time_to_warm_up(monkeypatch):
    """lerobot's default 1 s warm-up timed out twice on the SO-101 kit's USB camera
    ("Timed out waiting for frame"); 3 s connected every time."""
    import argparse

    import pytest

    pytest.importorskip("lerobot.robots.so_follower")
    import relia.robot.lerobot_robot as lr
    from relia import cli

    built = {}

    def fake(cfg, *a, **k):
        built["cfg"] = cfg

    monkeypatch.setattr(lr, "LerobotRobot", fake)
    monkeypatch.setattr(cli, "_robot_checks", lambda *a, **k: True)
    args = argparse.Namespace(robot="so101", port="/dev/null", a="p", b="q", camera=["wrist=0"],
                              force=False, fps=30, robot_id="arm", instruction="", task="pick",
                              max_s=20, device="cpu", side_bounds=None, demos=None)  # fmt: skip
    monkeypatch.setattr(cli, "_side_bounds", lambda a: None)
    cli._lerobot_robot(args)
    assert built["cfg"].cameras["wrist"].warmup_s >= 3
