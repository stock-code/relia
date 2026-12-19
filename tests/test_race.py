"""Tester: `relia race` runs both policies batch by batch on the same seeds and stops when the
anytime-valid test decides. Runners are faked here; the simulator path is the opt-in sim test."""

import random

from test_report import ep

from relia.core import store
from relia.races.race import race


def runner(name, p, rng, calls):
    def run(seeds):
        calls.append((name, list(seeds)))
        return [ep(name, s, ok=rng.random() < p) for s in seeds]

    return run


def test_race_stops_early_on_a_clear_gap_and_keeps_every_row(tmp_path):
    calls = []
    rng = random.Random(1)
    v, a, b = race(
        runner("old", 0.4, rng, calls), runner("new", 0.95, rng, calls), list(range(1000, 1500)),
        names=("old", "new"), out=tmp_path,
    )  # fmt: skip
    assert v.decision == "B better" and v.stopped_at < 500
    assert len(a) == len(b) == v.stopped_at  # stopped at the batch that decided
    assert [s for n, s in calls if n == "old"] == [s for n, s in calls if n == "new"]  # same seeds
    assert len(store.read(tmp_path / "old" / "episodes.jsonl")) == len(a)
    assert len(store.read(tmp_path / "new" / "episodes.jsonl")) == len(b)


def test_race_runs_to_the_budget_when_policies_are_equal(tmp_path):
    rng = random.Random(2)
    v, a, _ = race(
        runner("a", 0.8, rng, []), runner("b", 0.8, rng, []), list(range(1000, 1100)),
        names=("a", "b"), out=tmp_path,
    )  # fmt: skip
    assert v.decision == "can't tell yet" and len(a) == 100


def test_a_race_whose_chunks_replay_starting_states_stops_counting_at_the_first_repeat(tmp_path):
    # lerobot-eval's LIBERO starts every chunk at starting state 0 (found 2026-11-18), so a second
    # chunk adds no independent pairs: the anytime-valid test only holds on distinct ones.
    def libero_runner(name, ok):
        def run(seeds):
            rows = [ep(name, s, ok=ok(s), task="libero_object:0") for s in seeds]
            for i, r in enumerate(rows):
                r.params["start"] = i  # each chunk restarts at state 0
            return rows

        return run

    v, a, _ = race(
        libero_runner("a", lambda s: s % 3 == 0), libero_runner("b", lambda s: s % 3 != 2),
        list(range(1000, 1100)), names=("a", "b"), out=tmp_path,
    )  # fmt: skip
    assert len(a) == 20  # it ran a second chunk, saw it replayed the first, and stopped
    assert v.decision == "can't tell yet" and "starting states" in v.sentence
