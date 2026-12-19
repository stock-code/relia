"""CI gate: fail only on clear evidence the candidate is worse, corrected for many cells."""

from test_report import fixed_cell

from relia.cli import main
from relia.core import store
from relia.core.gate import gate


def run(tmp_path, name, cells):
    eps = []
    for (axis, sev), (k, n) in cells.items():
        eps += fixed_cell(name, axis, sev, k, n)
    f = tmp_path / name / "episodes.jsonl"
    store.append(f, eps)
    return f, eps


def test_clearly_worse_candidate_fails(tmp_path, capsys):
    fa, _ = run(tmp_path, "main", {("baseline", 0.0): (170, 200)})
    fb, _ = run(tmp_path, "pr", {("baseline", 0.0): (120, 200)})
    assert main(["gate", str(fa), str(fb)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("FAIL") and "baseline" in out


def test_equal_candidate_passes(tmp_path, capsys):
    fa, _ = run(tmp_path, "main", {("baseline", 0.0): (160, 200)})
    fb, _ = run(tmp_path, "pr", {("baseline", 0.0): (161, 200)})
    assert main(["gate", str(fa), str(fb)]) == 0
    assert capsys.readouterr().out.startswith("PASS")


def test_more_cells_need_stronger_evidence(tmp_path):
    # A 10-point drop is a clear fail on its own, but one such cell among ten is within the noise
    # you expect from checking ten cells, so the gate does not fail on it.
    one_a = {("baseline", 0.0): (160, 200)}
    one_b = {("baseline", 0.0): (140, 200)}
    # Unpaired runs (different seeds): this test is about multiplicity, not pairing.
    _, a1 = run(tmp_path / "1", "main", one_a)
    _, b1 = run(tmp_path / "1", "pr", one_b)
    for e in b1:
        e.seed += 10_000
    assert not gate(a1, b1).ok
    many_a = dict(one_a) | {("noise", s / 10): (30, 40) for s in range(1, 10)}
    many_b = dict(one_b) | {("noise", s / 10): (30, 40) for s in range(1, 10)}
    _, a10 = run(tmp_path / "10", "main", many_a)
    _, b10 = run(tmp_path / "10", "pr", many_b)
    for e in b10:
        e.seed += 10_000
    assert gate(a10, b10).ok


def _paired(name, outcomes, seed0=1000):
    from test_report import ep

    return [ep(name, seed0 + i, ok=o) for i, o in enumerate(outcomes)]


def test_paired_seeds_catch_a_regression_the_unpaired_interval_misses():
    # 200 shared seeds: the candidate loses 16 the main policy solved and gains 4 (80% -> 74%).
    # Unpaired, -14 to +2 points: "unsettled". Paired, 16 vs 4 discordant: a clear regression.
    main_ok = [True] * 144 + [True] * 16 + [False] * 4 + [False] * 36
    cand_ok = [True] * 144 + [False] * 16 + [True] * 4 + [False] * 36
    r = gate(_paired("main", main_ok), _paired("pr", cand_ok))
    assert not r.ok and r.lines[0].startswith("REGRESSION")


def test_paired_gate_rarely_fails_an_equal_candidate():
    import random

    rng = random.Random(4)
    fails = 0
    for _ in range(500):
        a, b = [], []
        for _ in range(200):
            u = rng.random()
            a.append(u < 0.8)
            b.append(u < 0.8 if rng.random() < 0.7 else rng.random() < 0.8)
        fails += not gate(_paired("main", a), _paired("pr", b)).ok
    assert fails / 500 <= 0.05


def test_gate_warns_when_the_runs_came_from_different_machines(tmp_path, capsys):
    """Found 2026-11-16: ACT rows made on a Mac (MPS) rerun on Linux (CPU) matched 0 of 20
    episodes and 5 of 20 changed outcome. A laptop baseline gated against a CI candidate measures
    the machines too; `compare` said so, the gate did not. The verdict stays; a warning is added.
    """
    base = {"relia": "abc1234", "torch": "2.15.0", "batch": 10}
    fa, a = run(tmp_path, "main", {("baseline", 0.0): (160, 200)})
    fb, b = run(tmp_path, "pr", {("baseline", 0.0): (161, 200)})
    for eps, f, extra in [
        (a, fa, {"machine": "Darwin arm64", "device": "mps"}),
        (b, fb, {"machine": "Linux aarch64", "device": "cpu"}),
    ]:
        for e in eps:
            e.setup = base | extra
        store.write(f, eps)
    assert main(["gate", str(fa), str(fb)]) == 0
    out = capsys.readouterr().out
    assert "Setup differs: device mps vs cpu; machine Darwin arm64 vs Linux aarch64" in out


def test_gate_says_nothing_extra_when_setups_match(tmp_path, capsys):
    fa, a = run(tmp_path, "main", {("baseline", 0.0): (160, 200)})
    fb, b = run(tmp_path, "pr", {("baseline", 0.0): (161, 200)})
    for eps, f in [(a, fa), (b, fb)]:
        for e in eps:
            e.setup = {"relia": "abc1234", "device": "cpu", "batch": 10}
        store.write(f, eps)
    main(["gate", str(fa), str(fb)])
    assert "Setup differs" not in capsys.readouterr().out


def test_gate_names_runs_without_a_setup_record_in_one_line(tmp_path, capsys):
    fa, _ = run(tmp_path, "main", {("baseline", 0.0): (160, 200)})
    fb, _ = run(tmp_path, "pr", {("baseline", 0.0): (161, 200)})
    main(["gate", str(fa), str(fb)])
    out = capsys.readouterr().out
    assert "Setup not recorded for main, pr" in out and "Setup differs" not in out


def _starts(name, outcomes_by_start, reps, seed0=1000):
    """Paired rows that replay starting states: `reps` episodes on each start, all alike."""
    from test_report import ep

    rows, seed = [], seed0
    for start, ok in enumerate(outcomes_by_start):
        for _ in range(reps):
            e = ep(name, seed, ok=ok)
            e.params["start"] = start
            rows.append(e)
            seed += 1
    return rows


def test_unsettled_cells_count_repeated_starting_states_in_the_episodes_needed():
    # LIBERO-style: 10 starting states replayed 8 times. Two states fail for the candidate.
    # The interval already counts states, not episodes; the episodes-needed estimate didn't.
    import math

    from relia.core.stats import clustered_paired, trials_needed_paired

    main = _starts("main", [True] * 10, reps=8)
    cand = _starts("cand", [False, False] + [True] * 8, reps=8)
    r = gate(main, cand)
    line = r.lines[0]
    assert r.ok and line.startswith("unsettled")
    a, b = [e.success for e in main], [e.success for e in cand]
    _, _, deff = clustered_paired(a, b, [e.params["start"] for e in main])
    naive = trials_needed_paired(16 / 80, 0)
    assert deff > 1
    assert f"~{math.ceil(naive * deff)} episodes each" in line
    assert f"~{naive} episodes" not in line


def test_one_starting_state_says_more_states_are_needed_instead_of_crashing():
    main = _starts("main", [True], reps=20)
    cand = _starts("cand", [True], reps=20)
    for e in cand[:4]:
        e.success = False
    line = gate(main, cand).lines[0]
    assert line.startswith("unsettled") and "starting states" in line and "inf" not in line


def test_compare_with_one_starting_state_does_not_crash():
    from relia.core.stats import compare

    a, b = [True] * 20, [False] * 4 + [True] * 16
    v = compare(a, b, paired=True, clusters=[0] * 20)
    assert v.decision == "can't tell yet" and "starting states" in v.sentence


def test_a_regression_whose_interval_ends_just_below_zero_says_so(tmp_path, capsys):
    # 40/100 -> 35/100 with the same seeds: every candidate success is also a main success, so
    # all 5 discordant pairs favour main and the interval's upper end is a fraction of a point
    # below zero. It must print below zero,
    # never "+0" or "-0", or the line reads as a regression that may be no change.
    fa, _ = run(tmp_path, "main", {("baseline", 0.0): (40, 100)})
    fb, _ = run(tmp_path, "pr", {("baseline", 0.0): (35, 100)})
    assert main(["gate", str(fa), str(fb)]) == 1
    out = capsys.readouterr().out
    assert "REGRESSION  baseline: 40% -> 35% (n=100/100), change -10 to -0.3 points" in out
    assert "to -0 " not in out and "+0 " not in out
