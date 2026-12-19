"""Tester: pick drops clearly worse checkpoints early and keeps the best, without dropping a
checkpoint that is not worse more than alpha of the time."""

import random

from test_report import ep

from relia.core import store
from relia.races.pick import pick


def runner(name, p, rng, calls=None):
    def run(seeds):
        if calls is not None:
            calls[name] = calls.get(name, 0) + len(seeds)
        return [ep(name, s, ok=rng.random() < p) for s in seeds]

    return run


def test_the_best_of_four_checkpoints_is_picked_and_losers_stop_early(tmp_path):
    rng, calls = random.Random(1), {}
    rates = {"step20k": 0.3, "step40k": 0.6, "step60k": 0.9, "step80k": 0.5}
    r = pick({n: runner(n, p, rng, calls) for n, p in rates.items()}, list(range(1000, 1600)),
             tmp_path)  # fmt: skip
    assert r.survivors == ["step60k"]
    assert calls["step20k"] < calls["step60k"]  # the worst stopped costing episodes first
    assert len(store.read(tmp_path / "step60k")) == calls["step60k"]
    assert "step60k is the pick" in r.sentence and "Dropped step20k" in r.sentence


def test_equal_checkpoints_are_dropped_at_most_alpha_of_the_time():
    wrong = 0
    for s in range(300):
        rng = random.Random(s)
        r = pick({n: runner(n, 0.7, rng) for n in "abc"}, list(range(300)), None)
        wrong += bool(r.dropped)
    assert wrong <= 15  # alpha = 0.05 of 300


def test_replayed_starting_states_stop_the_counting():
    def libero(name, p, rng):
        def run(seeds):
            rows = [ep(name, s, ok=rng.random() < p, task="t") for s in seeds]
            for i, e in enumerate(rows):
                e.params["start"] = i  # every batch replays starting states 0..9
            return rows

        return run

    rng = random.Random(3)
    r = pick({"a": libero("a", 0.2, rng), "b": libero("b", 0.9, rng)}, list(range(100)), None)
    assert len(r.rows["a"]) == 20  # ran a second batch, saw it replayed the first, stopped


def test_a_clean_pick_says_it_was_only_checked_clean_and_what_to_race_next():
    from relia.races.pick import clean_only_note

    note = clean_only_note("baseline", ["diff_30k", "teach_40k"])
    assert "without stress" in note
    assert "--axis camera_shift" in note and "--axis brightness" in note
    assert "diff_30k" in note and "teach_40k" in note
    assert clean_only_note("latency", ["a"]) is None
