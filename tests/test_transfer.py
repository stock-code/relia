"""Tester: relia transfer measures the sim-to-real gap of each checkpoint and says whether the
order simulation gives holds on the real robot. Sim and real are never pooled, intervals are the
ones compare uses, a bad input is exit 2, and a rank reversal is a result (exit 0)."""

import json
import random
from dataclasses import replace

import pytest

from relia.cli import main
from relia.core import store
from relia.core.stats import compare, compare_scores, newcombe_diff, trials_needed, wilson
from relia.core.transfer import needed_on_real, transfer


def eps(run, k, n, env, seed0=1000, order=0, scores=None, **over):
    """n baseline episodes, k of them successes, in a shuffled (fixed) order."""
    ok = [True] * k + [False] * (n - k)
    random.Random(order).shuffle(ok)
    return [
        replace(
            store.Episode(run, f"ckpt/{run}", env, f"{env}-task", seed0 + i, "baseline", 0.0,
                          ok[i], 1, [], score=scores[i] if scores else None),
            **over,
        )
        for i in range(n)
    ]  # fmt: skip


def write(tmp_path, where, rows):
    f = tmp_path / where / "episodes.jsonl"
    store.append(f, rows)
    return str(f)


def ckpt(tmp_path, name, sim, real, order=0):
    """--pair value for one checkpoint: (k, n) in sim and on the real robot."""
    s = write(tmp_path, f"sim_{name}", eps(name, *sim, "sim", order=order))
    r = write(tmp_path, f"real_{name}", eps(name, *real, "real", order=order + 50))
    return f"{name}={s}:{r}"


def run(capsys, *argv):
    code = main(["transfer", *argv])
    out, err = capsys.readouterr()
    return code, out, err


def report(capsys, *argv):
    code, out, _ = run(capsys, *argv, "--json")
    assert code == 0, out
    return json.loads(out)


def two(tmp_path, sim_a, real_a, sim_b, real_b):
    return ("--pair", ckpt(tmp_path, "base", sim_a, real_a, 1),
            "--pair", ckpt(tmp_path, "cand", sim_b, real_b, 2))  # fmt: skip


# ---- one checkpoint: the gap --------------------------------------------------------------


def test_one_checkpoint_reports_both_rates_and_the_gap(tmp_path, capsys):
    s = write(tmp_path, "sim_act", eps("act", 160, 200, "sim"))
    r = write(tmp_path, "real_act", eps("act", 10, 20, "real"))
    d = report(capsys, "--sim", s, "--real", r)
    (c,) = d["checkpoints"]
    assert c["name"] == "act" and d["pairs"] == [] and d["metric"] == "success"
    assert (c["sim"]["k"], c["sim"]["n"]) == (160, 200)
    assert (c["real"]["k"], c["real"]["n"]) == (10, 20)
    assert c["sim"]["ci"] == pytest.approx(wilson(160, 200))
    assert c["real"]["ci"] == pytest.approx(wilson(10, 20))
    assert c["gap"] == pytest.approx(0.5 - 0.8)
    assert c["gap_ci"] == pytest.approx(newcombe_diff(160, 200, 10, 20))
    assert c["gap_verdict"] == "real lower"
    code, out, _ = run(capsys, "--sim", s, "--real", r)
    assert code == 0
    assert "160/200" in out and "10/20" in out and "-30" in out
    assert "170/220" not in out  # never one denominator


def test_gap_that_is_not_settled_says_so(tmp_path, capsys):
    s = write(tmp_path, "sim_act", eps("act", 160, 200, "sim"))
    r = write(tmp_path, "real_act", eps("act", 7, 10, "real"))
    d = report(capsys, "--sim", s, "--real", r)
    assert d["checkpoints"][0]["gap_verdict"] == "can't tell yet"
    _, out, _ = run(capsys, "--sim", s, "--real", r)
    assert "can't tell yet" in out


def test_shared_seeds_do_not_narrow_the_gap(tmp_path):
    """Sim seed 1000 and real trial 1000 are not the same episode: the gap stays unpaired."""
    a = transfer([("x", eps("x", 30, 40, "sim"), eps("x", 20, 40, "real"))])
    b = transfer([("x", eps("x", 30, 40, "sim"), eps("x", 20, 40, "real", seed0=9000))])
    assert a["checkpoints"][0]["gap_ci"] == b["checkpoints"][0]["gap_ci"]


# ---- two or more: does the order hold? ----------------------------------------------------

CASES = {
    "confirmed": ((100, 200), (8, 40), (160, 200), (32, 40)),
    "flipped": ((100, 200), (32, 40), (160, 200), (8, 40)),
    "underpowered_real": ((100, 200), (5, 10), (160, 200), (6, 10)),
    "sim_tie": ((100, 200), (8, 40), (104, 200), (32, 40)),
    "real_tie": ((100, 200), (1000, 2000), (160, 200), (1000, 2000)),
}


@pytest.mark.parametrize("status", CASES)
def test_agreement_statuses(tmp_path, capsys, status):
    argv = two(tmp_path, *CASES[status])
    d = report(capsys, *argv)
    (p,) = d["pairs"]
    assert (p["a"], p["b"], p["status"]) == ("base", "cand", status)
    assert d["counts"][status] == 1 and sum(d["counts"].values()) == 1
    assert (p["real_trials_needed"] is not None) == (status == "underpowered_real")
    code, out, _ = run(capsys, *argv)
    assert code == 0 and p["sentence"] in out
    assert ("RANK REVERSAL" in out) == (status == "flipped")
    code, card, _ = run(capsys, *argv, "--markdown")
    assert code == 0 and card.startswith("### relia transfer: ")
    assert ("rank reversal" in card.splitlines()[0]) == (status == "flipped")
    assert status in card


def test_the_order_checkpoints_are_given_in_does_not_change_the_answer(tmp_path, capsys):
    for status in ("confirmed", "flipped", "underpowered_real"):
        argv = two(tmp_path / status, *CASES[status])
        d1, d2 = report(capsys, *argv), report(capsys, *argv[2:], *argv[:2])
        assert d1["pairs"][0]["status"] == d2["pairs"][0]["status"] == status
        need = [d["pairs"][0]["real_trials_needed"] for d in (d1, d2)]
        assert need[0] == need[1]


def test_verdicts_match_compare(tmp_path):
    a, b = eps("a", 100, 200, "sim", order=1), eps("b", 160, 200, "sim", order=2)
    ra, rb = eps("a", 8, 40, "real", order=3), eps("b", 32, 40, "real", order=4)
    p = transfer([("a", a, ra), ("b", b, rb)])["pairs"][0]
    for side, x, y in (("sim", a, b), ("real", ra, rb)):
        v = compare([e.success for e in x], [e.success for e in y], paired=True)
        assert p[side]["diff_ci"] == pytest.approx(v.diff_ci) and p[side]["paired"]
        assert p[side]["verdict"] == v.decision


def test_repeated_slots_are_counted_not_dropped():
    """Two sessions appended to one file reuse seeds: every episode counts, unpaired."""
    ra = eps("a", 5, 20, "real", order=1) + eps("a", 5, 20, "real", order=2)
    rb = eps("b", 15, 20, "real", order=3) + eps("b", 15, 20, "real", order=4)
    sim = eps("a", 50, 100, "sim"), eps("b", 90, 100, "sim", order=5)
    p = transfer([("a", sim[0], ra), ("b", sim[1], rb)])["pairs"][0]
    assert (p["real"]["n_a"], p["real"]["n_b"], p["real"]["paired"]) == (40, 40, False)


def test_three_checkpoints_give_every_pair(tmp_path, capsys):
    argv = []
    for i, (name, s, r) in enumerate(
        (("a", (60, 200), (8, 40)), ("b", (120, 200), (20, 40)), ("c", (190, 200), (38, 40)))
    ):
        argv += ["--pair", ckpt(tmp_path, name, s, r, i)]
    d = report(capsys, *argv)
    assert [(p["a"], p["b"]) for p in d["pairs"]] == [("a", "b"), ("a", "c"), ("b", "c")]
    assert d["counts"]["confirmed"] == 3
    _, out, _ = run(capsys, *argv)
    assert "each pair at 95% on its own" in out


# ---- trials needed ------------------------------------------------------------------------


def test_real_trials_needed_uses_the_real_rate_not_sims():
    """Sim 98% vs 90%, real near 50%: the same 8 points take far more trials near 50%."""
    need = needed_on_real(0.08, [True, False] * 20, [True, False] * 20)
    assert need == trials_needed(0.46, 0.54)
    assert need > 2 * trials_needed(0.90, 0.98)


def test_real_trials_needed_stays_inside_0_to_1():
    assert needed_on_real(0.5, [False] * 40, [False] * 40) == trials_needed(0.0, 0.5)
    assert needed_on_real(0.5, [True] * 40, [True] * 40) == trials_needed(0.5, 1.0)


def test_enough_real_trials_already_is_not_told_to_run_more(tmp_path, capsys):
    """200 real trials each would see sim's 30 points: asking for 40 would be nonsense."""
    argv = two(tmp_path, (100, 200), (100, 200), (160, 200), (108, 200))
    (p,) = report(capsys, *argv)["pairs"]
    assert p["status"] == "underpowered_real" and p["real_trials_needed"] < 200
    assert "probably smaller on the real robot" in p["sentence"]


def test_a_larger_real_gap_is_never_called_smaller():
    sim = eps("a", 0, 50, "sim"), eps("b", 30, 50, "sim", order=1)
    real = eps("a", 0, 2, "real"), eps("b", 2, 2, "real")
    (p,) = transfer([("a", sim[0], real[0]), ("b", sim[1], real[1])])["pairs"]
    if p["status"] == "underpowered_real":
        assert "probably smaller" not in p["sentence"]
    # +80 points on the arm, all from one starting state: new states are what is missing
    one = [
        [replace(e, params={"start": 0}) for e in eps(r, k, 20, "real", order=o)]
        for r, k, o in (("a", 2, 1), ("b", 18, 2))
    ]
    (p,) = transfer([("a", sim[0], one[0]), ("b", sim[1], one[1])])["pairs"]
    assert p["status"] == "underpowered_real" and p["real_trials_needed"] is None
    assert "starting states" in p["sentence"] and "probably smaller" not in p["sentence"]


# ---- partial credit -----------------------------------------------------------------------


def _scores(seed, n, mean):
    rng = random.Random(seed)
    return [min(1.0, max(0.0, rng.gauss(mean, 0.15))) for _ in range(n)]


def _scored(tmp_path, name, sim, real, seed):
    s = eps(name, 60, 60, "sim", scores=_scores(seed, 60, sim))
    r = eps(name, 30, 30, "real", scores=_scores(seed + 9, 30, real))
    paths = write(tmp_path, f"sim_{name}", s), write(tmp_path, f"real_{name}", r)
    return s, r, f"{name}={paths[0]}:{paths[1]}"


def test_metric_score(tmp_path, capsys):
    s, r, a = _scored(tmp_path, "a", 0.4, 0.3, 1)
    _, _, b = _scored(tmp_path, "b", 0.8, 0.6, 2)
    assert report(capsys, "--pair", a, "--pair", b)["counts"]["sim_tie"] == 1  # all succeed
    d = report(capsys, "--pair", a, "--pair", b, "--metric", "score")
    assert d["metric"] == "score" and d["counts"]["confirmed"] == 1
    c = d["checkpoints"][0]
    v = compare_scores([e.score for e in s], [e.score for e in r], paired=False)
    assert c["gap"] == pytest.approx(v.diff) and c["gap_ci"] == pytest.approx(v.diff_ci)
    assert "k" not in c["sim"] and c["sim"]["n"] == 60 and c["real"]["n"] == 30
    for flag in ([], ["--markdown"]):
        code, out, _ = run(capsys, "--pair", a, "--pair", b, "--metric", "score", *flag)
        assert code == 0 and "mean score" in out and "n=60" in out and "n=30" in out


def test_metric_score_missing_scores(tmp_path, capsys):
    _, _, a = _scored(tmp_path, "a", 0.4, 0.3, 1)
    none = ckpt(tmp_path, "b", (10, 20), (5, 10))
    code, out, err = run(capsys, "--pair", a, "--pair", none, "--metric", "score")
    assert code == 2 and out == "" and "record" in err and "score" in err
    mixed = eps("c", 10, 20, "sim", scores=[0.5] * 19 + [None])
    s = write(tmp_path, "sim_c", mixed)
    r = write(tmp_path, "real_c", eps("c", 10, 20, "real", scores=_scores(3, 20, 0.5)))
    d = report(capsys, "--sim", s, "--real", r, "--metric", "score")
    assert any("1 of c's 20 sim episodes record no score" in n for n in d["notes"])


def test_metric_score_single_real_episode_has_no_interval(tmp_path, capsys):
    s = write(tmp_path, "sim_c", eps("c", 20, 20, "sim", scores=_scores(1, 20, 0.5)))
    r = write(tmp_path, "real_c", eps("c", 1, 1, "real", scores=[0.5]))
    argv = ("--sim", s, "--real", r, "--metric", "score")
    d = report(capsys, *argv)
    assert d["checkpoints"][0]["real"]["ci"] is None
    assert d["checkpoints"][0]["gap_verdict"] == "can't tell yet"
    assert run(capsys, *argv)[0] == run(capsys, *argv, "--markdown")[0] == 0


def test_a_few_identical_scores_are_not_an_exact_mean():
    """Three real runs that all score 0.5 say nothing about the spread: no firm gap or winner."""
    sim_a = eps("a", 60, 60, "sim", scores=_scores(1, 60, 0.3))
    sim_b = eps("b", 60, 60, "sim", scores=_scores(2, 60, 0.8))
    flat = eps("a", 3, 3, "real", scores=[0.5] * 3)
    varied = eps("b", 20, 20, "real", scores=_scores(3, 20, 0.8))
    d = transfer([("a", sim_a, flat), ("b", sim_b, varied)], "score")
    c = d["checkpoints"][0]
    assert c["real"]["ci"] is None and c["gap_verdict"] == "can't tell yet"
    (p,) = d["pairs"]
    assert p["status"] == "underpowered_real" and p["real_trials_needed"] is None
    assert "at least 30" in p["sentence"] and "probably smaller" not in p["sentence"]
    many = eps("a", 40, 40, "real", scores=[0.5] * 40)  # 40 the same is evidence
    d = transfer([("a", sim_a, many)], "score")
    assert d["checkpoints"][0]["gap_verdict"] == "real higher"


# ---- what the reader must be told ---------------------------------------------------------


def test_notes_say_what_was_not_checked(tmp_path, capsys):
    a = ckpt(tmp_path, "a", (10, 20), (5, 10))
    d = report(capsys, "--pair", a)
    assert any("sim-task" in n and "real-task" in n for n in d["notes"])  # tasks differ in name
    stress = eps("b", 5, 20, "sim", order=3, axis="latency", severity=1.0)
    s = write(tmp_path, "sim_b", eps("b", 10, 20, "sim") + stress)
    r = write(tmp_path, "real_b", eps("b", 5, 10, "real"))
    d = report(capsys, "--sim", s, "--real", r)
    assert d["checkpoints"][0]["sim"]["n"] == 20
    assert any("20 stress episodes" in n for n in d["notes"])


def test_the_same_task_note_is_said_once(tmp_path, capsys):
    notes = report(capsys, *two(tmp_path, *CASES["confirmed"]))["notes"]
    assert [n for n in notes if "same task" in n] == [
        "base, cand: sim ran sim-task, the real robot real-task; not checked that they are the "
        "same task."
    ]


def test_different_tasks_between_checkpoints_are_flagged(tmp_path, capsys):
    a = ckpt(tmp_path, "a", (100, 200), (8, 40), 1)
    s = write(tmp_path, "sim_b", eps("b", 160, 200, "sim", task="other"))
    r = write(tmp_path, "real_b", eps("b", 32, 40, "real"))
    d = report(capsys, "--pair", a, "--pair", f"b={s}:{r}")
    assert any("different sim tasks" in n for n in d["notes"])


def test_simulator_rows_given_as_real_are_flagged():
    d = transfer([("a", eps("a", 20, 40, "aloha"), eps("a", 5, 10, "aloha"))])
    assert any("a: its real episodes were run in the aloha simulator" in n for n in d["notes"])
    d = transfer([("a", eps("a", 20, 40, "aloha"), eps("a", 5, 10, "real"))])
    assert not any("simulator" in n for n in d["notes"])


def test_repeated_starting_states_are_flagged():
    sim = [replace(e, params={"start": i % 5}) for i, e in enumerate(eps("a", 20, 40, "sim"))]
    d = transfer([("a", sim, eps("a", 5, 10, "real"))])
    assert any("5 starting states" in n for n in d["notes"])


def test_made_up_rows_say_so_first(tmp_path, capsys):
    s = write(tmp_path, "sim_a", eps("a", 10, 20, "sim"))
    r = write(tmp_path, "real_a", eps("a", 5, 10, "real", setup={"robot": "fake"}))
    d = report(capsys, "--sim", s, "--real", r)
    assert d["notices"]
    assert run(capsys, "--sim", s, "--real", r)[1].startswith("Fake robot")


# ---- inputs -------------------------------------------------------------------------------


def test_repeated_sim_and_real_match_in_order(tmp_path, capsys):
    argv = two(tmp_path, *CASES["confirmed"])
    want = report(capsys, *argv)
    pairs = [a.split("=", 1)[1].rsplit(":", 1) for a in argv if "=" in a]
    flags = [x for s, r in pairs for x in ("--sim", s, "--real", r)]
    assert report(capsys, *flags)["pairs"] == want["pairs"]


def test_same_run_name_twice_falls_back_to_the_paths(tmp_path, capsys):
    argv = []
    for d, k in (("ckpt20k", 100), ("ckpt40k", 160)):
        argv += ["--sim", write(tmp_path, f"{d}/sim", eps("act", k, 200, "sim"))]
        argv += ["--real", write(tmp_path, f"{d}/real", eps("act", k // 5, 40, "real"))]
    names = [c["name"] for c in report(capsys, *argv)["checkpoints"]]
    assert len(set(names)) == 2 and "ckpt20k" in names[0] and "ckpt40k" in names[1]


def test_reads_evaluation_outputs(tmp_path, capsys):
    f = tmp_path / "real.csv"
    f.write_text("seed,success\n" + "".join(f"{i},{int(i % 2)}\n" for i in range(20)))
    s = write(tmp_path, "sim_a", eps("a", 90, 100, "sim"))
    d = report(capsys, "--pair", f"a={s}:{f}")
    assert (d["checkpoints"][0]["real"]["k"], d["checkpoints"][0]["real"]["n"]) == (10, 20)


def test_a_colon_in_a_path_is_resolved_by_what_exists(tmp_path, capsys):
    s = write(tmp_path, "run_12:30", eps("a", 10, 20, "sim"))
    r = write(tmp_path, "real_a", eps("a", 5, 10, "real"))
    assert report(capsys, "--pair", f"a={s}:{r}")["checkpoints"][0]["sim"]["n"] == 20


@pytest.mark.parametrize("flag", ([], ["--json"], ["--markdown"]))
def test_bad_input_is_exit_2(tmp_path, capsys, flag):
    s = write(tmp_path, "sim_a", eps("a", 10, 20, "sim"))
    r = write(tmp_path, "real_a", eps("a", 5, 10, "real"))
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    stress = write(tmp_path, "stress", eps("a", 5, 10, "sim", axis="latency", severity=1.0))
    mixed = write(tmp_path, "mixed", eps("a", 5, 10, "sim") + eps("b", 5, 10, "sim"))
    cases = {
        "needs": [],
        "--sim and --real": ["--sim", s],
        "not both": ["--sim", s, "--real", r, "--pair", f"a={s}:{r}"],
        "NAME=SIM:REAL": ["--pair", f"{s}:{r}"],
        "NAME=SIM:REAL ": ["--pair", f"a={s}"],
        " NAME=SIM:REAL": ["--pair", f"={s}:{r}"],
        "twice": ["--pair", f"a={s}:{r}", "--pair", f"a={s}:{r}"],
        "nope.jsonl": ["--sim", s, "--real", str(tmp_path / "nope.jsonl")],
        "empty.jsonl": ["--sim", s, "--real", str(empty)],
        "baseline": ["--sim", stress, "--real", r],
        "more than one run": ["--sim", mixed, "--real", r],
        "same file": ["--sim", s, "--real", s],
        "real-robot episodes": ["--sim", r, "--real", s],
    }
    for want, argv in cases.items():
        code, out, err = run(capsys, *argv, *flag)
        assert code == 2, argv
        if flag == ["--json"]:
            d = json.loads(out)
            assert d["verdict"] == "error" and want.strip() in d["error"], d
        else:
            assert out == "" and err.startswith("relia: ") and want.strip() in err, err


def test_json_and_markdown_together_exit_2(capsys):
    code, out, err = run(capsys, "--sim", "a", "--real", "b", "--json", "--markdown")
    assert code == 2 and out == "" and "pick one" in err


def test_card_escapes_pipes_and_shows_each_denominator(tmp_path, capsys):
    s = write(tmp_path, "sim_a", eps("a", 10, 20, "sim"))
    r = write(tmp_path, "real_a", eps("a", 5, 10, "real"))
    _, card, _ = run(capsys, "--pair", f"a|b={s}:{r}", "--markdown")
    assert "a\\|b" in card and "10/20, 50% (" in card and "5/10, 50% (" in card
