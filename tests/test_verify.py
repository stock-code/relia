"""Tester: `relia verify` reruns a sample of stored batches and says whether they reproduce.

Overnight 2026-11-15 this was done by hand with scratch scripts: ACT rows reproduced 420 of 420,
SmolVLA rows 18 of 50. The check is the product's promise ("same seed, same rows"), so it is a
command now. Runners are faked here."""

from test_report import ep

from relia.core import store
from relia.races.verify import batches, verify


def _run(n=30, cells=(("baseline", 0.0),)):
    eps = []
    for axis, sev in cells:
        eps += [ep("act", 1000 + i, axis, sev, ok=i % 3 != 0) for i in range(n)]
    return eps


def test_batches_follow_the_stored_cell_order_in_tens():
    eps = _run(25, (("baseline", 0.0), ("noise", 1.0)))
    got = batches(eps, 10)
    assert [(c, len(s)) for c, s in got] == [
        (("baseline", 0.0), 10), (("baseline", 0.0), 10), (("baseline", 0.0), 5),
        (("noise", 1.0), 10), (("noise", 1.0), 10), (("noise", 1.0), 5),
    ]  # fmt: skip
    assert got[1][1] == list(range(1010, 1020))


def test_identical_rerun_reproduces_everything():
    stored = _run()
    by_seed = {e.seed: e for e in stored}
    calls = []

    def runner(cell, seeds):
        calls.append(seeds)
        return [store.Episode(**{**vars(by_seed[s])}) for s in seeds]

    r = verify(stored, runner, sample=2, batch=10, seed=0)
    assert len(calls) == 2 and r.checked == 20 and r.identical == 20 and r.outcome_changed == 0
    assert r.sentence.startswith("Reproduced: 20 of 20 rerun episodes matched exactly")


def test_a_changed_trace_and_outcome_are_counted_and_named():
    stored = _run(10)

    def runner(cell, seeds):
        out = [store.Episode(**{**vars(e)}) for e in stored]
        out[0].rewards = [*out[0].rewards, 9]
        out[1].success = not out[1].success
        return out

    r = verify(stored, runner, sample=1, batch=10, seed=0)
    assert r.identical == 8 and r.outcome_changed == 1
    assert "Not reproduced: 8 of 10" in r.sentence and "1 changed outcome" in r.sentence
    assert r.first_mismatch == ("baseline", 0.0, 1000)


def test_rows_stored_without_a_trace_compare_on_outcome_and_steps():
    # so101-sim rows made before the stage trace was recorded have rewards=[]; a rerun now
    # records one. They still reproduce when outcome and steps match, and not when they don't.
    stored = _run()
    for e in stored:
        e.rewards = []
    by_seed = {e.seed: e for e in stored}

    def runner(cell, seeds):
        return [store.Episode(**{**vars(by_seed[s]), "rewards": [0, 1, 2]}) for s in seeds]

    assert verify(stored, runner, sample=2).identical == 20

    def changed(cell, seeds):
        return [store.Episode(**{**vars(by_seed[s]), "rewards": [0], "steps": 1}) for s in seeds]

    assert verify(stored, changed, sample=2).identical == 0


def test_a_rerun_that_drew_different_stress_is_not_reproduced_even_with_the_same_outcomes():
    # verify compared outcome, steps and trace, not the stress the rerun drew: a seeding change
    # that flipped camera_shift from +12% to -12% could still "reproduce" by luck.
    stored = _run(cells=(("camera_shift", 1.0),))
    for e in stored:
        e.params = {"placement": {"x_mm": 100.0}, "stress": {"dx": 0.12}}
    by_seed = {e.seed: e for e in stored}

    def same(cell, seeds):
        return [store.Episode(**vars(by_seed[s])) for s in seeds]

    assert verify(stored, same, sample=2).identical == 20

    def flipped(cell, seeds):
        out = []
        for s in seeds:
            e = store.Episode(**vars(by_seed[s]))
            e.params = {**e.params, "stress": {"dx": -0.12}}
            out.append(e)
        return out

    r = verify(stored, flipped, sample=2)
    assert r.identical == 0 and r.outcome_changed == 0 and "stress" in r.sentence


def test_gym_rows_keep_their_stress_draw_in_params_and_it_is_checked_too():
    stored = _run(cells=(("brightness", 1.0),))
    for e in stored:
        e.params = {"factor": 0.4}
    by_seed = {e.seed: e for e in stored}

    def other(cell, seeds):
        return [store.Episode(**{**vars(by_seed[s]), "params": {"factor": 0.7}}) for s in seeds]

    assert verify(stored, other, sample=2).identical == 0


def test_rows_stored_without_a_stress_record_still_verify_on_the_rest():
    stored = _run(cells=(("camera_shift", 1.0),))
    by_seed = {e.seed: e for e in stored}

    def drew(cell, seeds):
        return [store.Episode(**{**vars(by_seed[s]), "params": {"dx": 0.12}}) for s in seeds]

    assert verify(stored, drew, sample=2).identical == 20


def test_rows_from_an_env_verify_cant_rerun_say_so_instead_of_crashing(tmp_path, capsys):
    """Early so101-sim rows (env "sim", no setup recorded) crashed verify with KeyError: 'sim'."""
    from relia.cli import main
    from relia.core import store

    f = tmp_path / "rows" / "episodes.jsonl"
    store.append(f, [store.Episode("act10k", "ckpt", "sim", "pick up the box", 0, "baseline", 0.0,
                                   True, 10, [0, 1], None)])  # fmt: skip
    assert main(["verify", str(f), "--batches", "1"]) == 2
    out = capsys.readouterr().out
    assert "can't rerun" in out and "sim" in out
    real = tmp_path / "real" / "episodes.jsonl"
    store.append(real, [store.Episode("a", "ckpt", "real", "t", 0, "baseline", 0.0, True, 10,
                                      [0, 1], None, setup={"robot": "so101"})])  # fmt: skip
    assert main(["verify", str(real), "--batches", "1"]) == 2
    assert "real arm" in capsys.readouterr().out
