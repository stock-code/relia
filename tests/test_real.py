"""Tester: real-robot comparisons with a person resetting the scene. The robot and the person
are faked; what is checked is the schedule, the guarantee of the early stop, and that no
session can leave the two runs holding different pairs."""

import random

import pytest

from relia.core import stats, store
from relia.races.real import (
    AutoOperator,
    FakeRobot,
    RobotRun,
    Workspace,
    progress,
    race_real,
    schedule,
)

WS = Workspace()
NAMES = ("old", "new")
POLICIES = ("ckpt/old", "ckpt/new")


def sim(p_old, p_new, seed, n=200, out=None, operator=None):
    robot = FakeRobot({"ckpt/old": p_old, "ckpt/new": p_new}, random.Random(seed))
    return race_real(
        robot, operator or AutoOperator(), POLICIES, NAMES, "pick cube", schedule(seed, n, WS),
        out,
    )  # fmt: skip


def test_placements_snap_to_the_grid_and_stay_inside_the_workspace():
    rng = random.Random(0)
    for _ in range(500):
        p = WS.draw(rng)
        assert 0 <= p["x_mm"] <= 200 and p["x_mm"] % 10 == 0
        assert 0 <= p["y_mm"] <= 150 and p["y_mm"] % 10 == 0
        assert 0 <= p["yaw_deg"] <= 90 and p["yaw_deg"] % 15 == 0


def test_the_schedule_is_fixed_by_the_seed_and_balances_who_goes_first():
    s = schedule(7, 101, WS)
    assert s == schedule(7, 101, WS) and s != schedule(8, 101, WS)
    for i in range(0, 100, 2):
        assert {s[i].order, s[i + 1].order} == {"ab", "ba"}
    assert len({tuple(sorted(p.placement.items())) for p in s}) > 50  # fresh placements


def test_a_clear_gap_is_found_quickly():
    stops = []
    for seed in range(200):
        v, a, b = sim(0.8, 0.4, seed, n=100)
        assert len(a) == len(b)
        if v.decision == "A better":
            stops.append(v.stopped_at)
        assert v.decision != "B better"
    assert len(stops) >= 0.9 * 200
    stops.sort()
    assert stops[len(stops) // 2] <= 40  # median pairs to decide 80% vs 40%


def test_equal_policies_are_called_different_at_most_alpha_of_the_time():
    wrong = sum(sim(0.6, 0.6, seed)[0].decision != "can't tell yet" for seed in range(1000))
    assert wrong <= 50  # alpha = 0.05, checked after every pair


def test_it_stops_at_the_first_pair_that_decides(tmp_path):
    v, a, _ = sim(0.9, 0.1, 3, out=tmp_path)
    assert v.decision == "A better" and v.stopped_at == len(a)
    assert len(store.read(tmp_path / "old")) == len(store.read(tmp_path / "new")) == len(a)


def test_rows_say_what_happened_and_compare_agrees(tmp_path):
    v, a, b = sim(0.9, 0.3, 4, out=tmp_path)
    sched = schedule(4, 200, WS)
    for x, y, p in zip(a, b, sched, strict=False):
        assert x.seed == y.seed == p.index and x.env == "real" and x.task == "pick cube"
        assert x.params["placement"] == y.params["placement"] == p.placement
        assert x.params["order"] == p.order and x.params["operator"] == "auto"
        assert "start" not in x.params  # placements never repeat; the replay rule must not fire
    ra, rb = store.read(tmp_path / "old"), store.read(tmp_path / "new")
    again = stats.sequential_paired([e.success for e in ra], [e.success for e in rb], 0.05, 1)
    assert again.decision == v.decision and again.stopped_at == v.stopped_at


class Scripted(AutoOperator):
    """Marks from the fake robot, with chosen redos and a chosen point to stop the session."""

    def __init__(self, redo=(), stop_after=None):
        super().__init__("pat")
        self.redo = set(redo)  # (pair index, name) to mark "redo" once
        self.stop_after = stop_after  # raise after this many episodes
        self.episodes = 0
        self.placed = []

    def place(self, pair, policy):
        self.placed.append((pair.index, policy))

    def mark(self, pair, policy, run):
        self.episodes += 1
        if self.stop_after is not None and self.episodes > self.stop_after:
            raise KeyboardInterrupt
        if (pair.index, policy) in self.redo:
            self.redo.discard((pair.index, policy))
            return "redo"
        return super().mark(pair, policy, run)


def test_a_redo_runs_only_that_episode_again_and_is_recorded(tmp_path):
    op = Scripted(redo={(2, "new")})
    _, a, b = sim(0.7, 0.7, 5, n=6, out=tmp_path, operator=op)
    assert op.placed.count((2, "new")) == 2 and op.placed.count((2, "old")) == 1
    assert a[2].params["redo"] == b[2].params["redo"] == 1
    assert all(e.params["redo"] == 0 for e in a if e.seed != 2)


def test_endless_redos_stop_with_a_clear_message():
    class Broken(AutoOperator):
        def mark(self, pair, policy, run):
            return "redo"

    with pytest.raises(RuntimeError, match="check the robot"):
        sim(0.7, 0.7, 6, operator=Broken())


def test_a_session_stopped_mid_pair_resumes_to_the_same_rows(tmp_path):
    whole = tmp_path / "whole"
    _, full_a, full_b = sim(0.7, 0.5, 9, n=30, out=whole)
    part = tmp_path / "part"
    with pytest.raises(KeyboardInterrupt):
        sim(0.7, 0.5, 9, n=30, out=part, operator=Scripted(stop_after=11))  # mid pair 6
    assert len(store.read(part / "old")) == len(store.read(part / "new")) == 5
    # the robot's random stream differs after a stop, so compare the schedule, not outcomes
    _, a, b = race_real(
        FakeRobot({"ckpt/old": 0.7, "ckpt/new": 0.5}, random.Random(9)), AutoOperator(),
        POLICIES, NAMES, "pick cube", schedule(9, 30, WS), part,
    )  # fmt: skip
    assert [e.seed for e in a] == [e.seed for e in b] == list(range(len(a)))
    assert [e.params["placement"] for e in a[:5]] == [e.params["placement"] for e in full_a[:5]]
    assert len(store.read(part / "old")) == len(a)
    assert full_b  # the uninterrupted run wrote rows too


def test_a_half_written_pair_moves_to_orphans_and_runs_again(tmp_path):
    sim(0.7, 0.5, 10, n=4, out=tmp_path)
    old = store.read(tmp_path / "old")
    extra = store.Episode(**{**old[0].__dict__, "seed": len(old)})
    store.append(tmp_path / "old" / "episodes.jsonl", [extra])  # as if stopped before "new"
    _, a, _ = sim(0.7, 0.5, 10, n=8, out=tmp_path)
    assert len(store.read(tmp_path / "old")) == len(store.read(tmp_path / "new")) == len(a)
    assert store.read(tmp_path / "old" / "orphans.jsonl")[0].seed == len(old)


def test_resuming_with_a_different_schedule_is_refused(tmp_path):
    sim(0.7, 0.5, 11, n=4, out=tmp_path)
    with pytest.raises(ValueError, match="different schedule"):
        sim(0.7, 0.5, 12, n=8, out=tmp_path)


def test_a_real_robot_needs_a_person_to_mark():
    with pytest.raises(ValueError, match="FakeRobot"):
        AutoOperator().mark(None, "old", RobotRun())


def test_the_fake_session_runs_from_the_command_line_and_compare_reads_it(tmp_path, capsys):
    from relia.cli import main

    out = tmp_path / "cube"
    args = ["race-real", "--a", "ckpt/old", "--b", "ckpt/new", "--name-a", "old", "--name-b",
            "new", "--task", "cube into bin", "--out", str(out), "--robot", "fake", "--fake",
            "0.9,0.2", "--seed", "1"]  # fmt: skip
    assert main(args) == 0
    said = capsys.readouterr().out
    assert "after 1 pairs" in said and "old is better than new" in said and "placements" in said
    assert main(["compare", str(out / "old"), str(out / "new")]) == 0
    assert main(args) == 0  # rerun: already decided, resumes and runs nothing more
    assert len(store.read(out / "old")) == len(store.read(out / "new"))


def test_a_fake_robot_session_is_never_reported_as_a_real_result(tmp_path):
    # --robot fake draws outcomes at random to rehearse a session; its card must say so
    from relia.cli import main
    from relia.core.report import markdown_card, sim_vs_arm, write_report

    out = tmp_path / "cube"
    assert main(["race-real", "--a", "ckpt/old", "--b", "ckpt/new", "--name-a", "old",
                 "--name-b", "new", "--task", "cube into bin", "--out", str(out), "--robot",
                 "fake", "--fake", "0.9,0.2", "--seed", "1"]) == 0  # fmt: skip
    files = [out / "old" / "episodes.jsonl", out / "new" / "episodes.jsonl"]
    notice = "Fake robot: outcomes drawn at random by `relia race-real --robot fake`"
    assert notice in markdown_card(files)
    page = write_report(files, tmp_path / "r.html").read_text()
    html_notice = notice.replace(
        "`relia race-real --robot fake`", "<code>relia race-real --robot fake</code>"
    )
    assert html_notice in page and "real-robot" not in page
    assert sim_vs_arm({f: store.read(f) for f in files}) == []


def test_the_so101_robot_asks_for_its_serial_port_before_anything_moves(tmp_path):
    from relia.cli import main

    args = ["race-real", "--a", "x", "--b", "y", "--task", "t", "--out", str(tmp_path)]
    with pytest.raises(SystemExit, match="--port"):
        main(args)
    assert not any(tmp_path.iterdir())  # no rows, no folders


def test_the_terminal_operator_tells_where_to_place_and_reads_y_n_r():
    from relia.races.real import Pair, TerminalOperator

    replies = iter(["", "maybe", "Y", "", "r", "", "no"])
    said = []

    def ask(q):
        said.append(q)
        return next(replies)

    op = TerminalOperator("pat", "cube into bin", 50, ask=ask, say=said.append)
    pair = Pair(6, {"x_mm": 120.0, "y_mm": 80.0, "yaw_deg": 30.0}, "ab")
    op.place(pair, "old")
    assert op.mark(pair, "old", RobotRun()) == "success"  # "maybe" asked again
    op.place(pair, "new")
    assert op.mark(pair, "new", RobotRun()) == "redo"
    op.place(pair, "new")
    assert op.mark(pair, "new", RobotRun()) == "fail"
    text = "\n".join(said)
    assert "Pair 7 of up to 50" in text and "x 120 mm, y 80 mm, rotated 30°" in text
    assert "Type y, n or r." in text


def test_the_placement_sheet_is_drawn_in_real_millimetres(tmp_path, capsys):
    import re

    from relia.cli import main
    from relia.races.real import sheet_html

    page = sheet_html(Workspace((0.0, 200.0), (0.0, 150.0), (0.0, 90.0)), "cube into bin")
    w, h = re.search(
        r'width="([\d.]+)mm" height="([\d.]+)mm" viewBox="0 0 ([\d.]+)', page
    ).groups()[:2]
    assert float(w) == 230 and float(h) == 205  # 1 svg unit = 1 mm, so print scale is checkable
    assert 'width="100" height="3"' in page and "must measure 100 mm" in page
    assert all(f">{a}°<" in page for a in (0, 15, 30, 45, 60, 75, 90))
    assert page.count('class="major"') == 5 + 4  # x 0..200 and y 0..150 every 50 mm
    out = tmp_path / "sheet.html"
    args = ["race-real", "--a", "x", "--b", "y", "--task", "t", "--out", str(tmp_path / "runs"),
            "--sheet", str(out)]  # fmt: skip
    assert main(args) == 0 and out.read_text().startswith("<!doctype html>")
    assert not (tmp_path / "runs").exists()  # the sheet runs nothing


def test_a_blind_session_never_shows_the_person_which_policy_ran(tmp_path, capsys):
    op = Scripted()
    robot = FakeRobot({"ckpt/old": 0.8, "ckpt/new": 0.3}, random.Random(13))
    v, a, _ = race_real(
        robot, op, POLICIES, NAMES, "pick cube", schedule(13, 60, WS), tmp_path, blind=True,
        on_pair=progress(NAMES, 0.05, True),
    )  # fmt: skip
    shown = {name for _, name in op.placed}
    assert shown == {"first", "second"}
    said = capsys.readouterr().out
    assert "old" not in said and "new" not in said and "evidence" in said
    assert all(e.params["blind"] for e in a) and v.decision == "A better"


def test_the_report_maps_where_on_the_table_each_policy_fails(tmp_path):
    from relia.core.report import placement_regions, write_report

    sim(0.8, 0.5, 21, n=40, out=tmp_path)
    rows = store.read(tmp_path / "old")
    regions = dict(placement_regions(rows))
    assert set(regions) == {"near left", "near right", "far left", "far right"}
    assert sum(r.n for r in regions.values()) == len(rows)
    page = write_report([tmp_path / "old", tmp_path / "new"], tmp_path / "r.html").read_text()
    assert "Where on the table it fails" in page and page.count('class="placemap"') == 2
    assert "real-robot episodes" in page and "simulated episodes" not in page


def test_a_simulated_session_is_never_reported_as_real(tmp_path):
    from relia.core.report import write_report

    class SimArm(FakeRobot):  # a simulator behind the robot interface reports env="sim"
        def run(self, policy, pair):
            r = super().run(policy, pair)
            return RobotRun(steps=r.steps, truth=r.truth, env="sim")

    robot = SimArm({"ckpt/old": 0.5, "ckpt/new": 0.5}, random.Random(5))
    race_real(robot, AutoOperator(), POLICIES, NAMES, "pick cube", schedule(5, 20, WS), tmp_path)
    rows = store.read(tmp_path / "old")
    assert rows and all(e.env == "sim" for e in rows)
    page = write_report([tmp_path / "old", tmp_path / "new"], tmp_path / "r.html").read_text()
    assert "simulated episodes" in page and "real-robot" not in page


def test_the_report_says_why_race_real_failures_have_no_label(tmp_path):
    from relia.core.report import write_report

    sim(0.5, 0.5, 8, n=30, out=tmp_path)
    page = write_report([tmp_path / "old", tmp_path / "new"], tmp_path / "r.html").read_text()
    assert "Most common failure" not in page
    assert "race-real session records only whether each episode succeeded" in page


def test_the_card_says_once_why_race_real_failures_have_no_label(tmp_path):
    from relia.core.report import markdown_card

    sim(0.5, 0.5, 8, n=30, out=tmp_path)
    md = markdown_card([tmp_path / "old", tmp_path / "new"])
    assert md.count("Failures not labelled") == 1
    assert "rule-based" not in md  # no rule labelled these rows, so the card doesn't say it


def test_race_real_rows_record_their_setup(tmp_path):
    from relia.cli import main
    from relia.core.report import write_report

    out = tmp_path / "s"
    assert main(["race-real", "--a", "x", "--b", "y", "--task", "t", "--out", str(out),
                 "--robot", "fake", "--fake", "0.5,0.5", "--max", "6"]) == 0  # fmt: skip
    rows = store.read(out / "a") + store.read(out / "b")
    assert rows and all(e.setup.get("robot") == "fake" and "python" in e.setup for e in rows)
    page = write_report([out / "a", out / "b"], tmp_path / "r.html").read_text()
    assert "predate setup records" not in page


def _session(tmp_path, name, seed, env, p, n=40):
    from relia.races import real

    class Arm(FakeRobot):
        def run(self, policy, pair):
            r = super().run(policy, pair)
            return RobotRun(steps=r.steps, truth=r.truth, env=env)

    out = tmp_path / name
    robot = Arm({"ckpt": p, "ckpt2": p}, random.Random(seed))
    real.race_real(robot, AutoOperator(), ("ckpt", "ckpt2"), (name, name + "2"), "pick cube",
                   schedule(seed, n, WS), out)  # fmt: skip
    return out / name


def test_sessions_on_other_placements_are_not_paired_by_seed_number(tmp_path, capsys):
    from relia.cli import main

    a = _session(tmp_path, "mon", 1, "real", 0.5)
    b = _session(tmp_path, "tue", 2, "real", 0.5)  # another schedule: seed 3 is another spot
    assert main(["compare", str(a), str(b)]) == 0
    said = capsys.readouterr().out
    assert "Not paired" in said and "placements" in said


def test_sim_and_real_on_the_same_placements_show_the_gap(tmp_path, capsys):
    from relia.cli import main

    s = _session(tmp_path, "sim", 3, "sim", 0.8)
    r = _session(tmp_path, "arm", 3, "real", 0.4)
    assert main(["compare", str(s), str(r)]) == 0
    said = capsys.readouterr().out
    assert "Paired on the" in said and "Sim-to-real: of" in said and "only on the arm" in said


def test_a_fake_robot_rehearsal_is_not_compared_as_the_arm(tmp_path, capsys):
    from relia.cli import main

    s = _session(tmp_path, "sim", 3, "sim", 0.8)
    r = _session(tmp_path, "arm", 3, "real", 0.4)
    rows = store.read(r)
    for e in rows:
        e.setup = {"robot": "fake"}  # what `race-real --robot fake` records
    store.write(r / "episodes.jsonl", rows)
    assert main(["compare", str(s), str(r)]) == 0
    said = capsys.readouterr().out
    assert "Sim-to-real" not in said and said.startswith("Fake robot: outcomes drawn at random")


def test_the_report_maps_sim_against_arm_placement_by_placement(tmp_path):
    from relia.core.report import sim_vs_arm, write_report

    s = _session(tmp_path, "sim", 3, "sim", 0.8)
    r = _session(tmp_path, "arm", 3, "real", 0.4)
    runs = {s: store.read(s), r: store.read(r)}
    ((sim, arm, g),) = sim_vs_arm(runs)
    assert (sim, arm) == ("sim", "arm") and sum(len(v) for v in g.values()) == len(runs[s])
    sim_ok = sum(e.success for e in runs[s])
    assert len(g["both"]) + len(g["sim"]) == sim_ok
    page = write_report([s, r], tmp_path / "r.html").read_text()
    assert "sim in sim vs arm on the arm" in page and "Only in sim" in page


def test_rerun_replays_each_stored_row_on_its_own_placement():
    # `relia verify` on sim-robot rows: every row is rerun at its stored placement and order,
    # and the rerun row carries the outcome the simulator reports now.
    from relia.races.real import Pair, RobotRun, rerun

    seen = []

    class Sim:
        def run(self, policy, pair):
            seen.append((policy, pair))
            return RobotRun(steps=50 + pair.index, truth=pair.index % 2 == 0, env="sim")

    rows = [
        _sim_row("a", 0, {"x_mm": 10.0, "y_mm": 20.0, "yaw_deg": 0.0}, "ab", True),
        _sim_row("a", 1, {"x_mm": 30.0, "y_mm": 40.0, "yaw_deg": 90.0}, "ba", True),
    ]
    out = rerun(Sim(), rows)(("baseline", 0.0), [0, 1])
    assert seen == [
        ("ckpt/a", Pair(0, {"x_mm": 10.0, "y_mm": 20.0, "yaw_deg": 0.0}, "ab")),
        ("ckpt/a", Pair(1, {"x_mm": 30.0, "y_mm": 40.0, "yaw_deg": 90.0}, "ba")),
    ]
    assert [(e.seed, e.success, e.steps, e.env) for e in out] == [
        (0, True, 50, "sim"),
        (1, False, 51, "sim"),
    ]
    assert out[0].setup == rows[0].setup


def test_verify_flags_a_sim_row_whose_outcome_changed():
    from relia.races.real import RobotRun, rerun
    from relia.races.verify import verify

    class Sim:
        def run(self, policy, pair):
            i = pair.index  # same steps as stored; index 1 now fails
            return RobotRun(steps=50 + i if i % 2 == 0 else 60, truth=i != 1, env="sim")

    rows = [_sim_row("a", i, {"x_mm": 10.0 * i, "y_mm": 0.0, "yaw_deg": 0.0}, "ab", True)
            for i in range(3)]  # fmt: skip
    v = verify(rows, rerun(Sim(), rows), sample=3, batch=1)
    assert (v.checked, v.identical, v.outcome_changed) == (3, 2, 1)


def _sim_row(run, i, placement, order, ok):
    from relia.core import store

    return store.Episode(
        run=run, policy=f"ckpt/{run}", env="sim", task="pick up the box", seed=i, axis="baseline",
        severity=0.0, success=ok, steps=50 + i if i % 2 == 0 else 60, rewards=[], clip=None,
        wall_s=1.0, params={"placement": placement, "order": order, "operator": "sim", "redo": 0,
                            "blind": False},
        setup={"robot": "so101-sim", "sim_size": "320x240", "max_s": 10.0, "fps": 30},
    )  # fmt: skip


def test_the_policy_seed_comes_from_what_the_rows_store():
    from relia.races import real

    a = real.Pair(3, {"x_mm": 100.0, "y_mm": 120.0}, "ab")
    same = real.Pair(3, {"y_mm": 120.0, "x_mm": 100.0}, "ba")  # order of who goes first: no matter
    assert real.policy_seed(a) == real.policy_seed(same)
    assert real.policy_seed(a) != real.policy_seed(real.Pair(4, a.placement, "ab"))
    assert real.policy_seed(a) != real.policy_seed(real.Pair(3, {"x_mm": 101.0}, "ab"))


def test_verify_says_when_rows_predate_policy_seeding():
    from relia.races import real

    assert real.seeding_note({}, identical=0, checked=3)  # old rows, mismatch: say why
    assert real.seeding_note({}, identical=3, checked=3) is None
    assert real.seeding_note(dict(real.SEEDING), identical=0, checked=3) is None
