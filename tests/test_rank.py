import random

from relia.core import store
from relia.core.rank import Trial, from_csv, from_episodes, rank


def trials(policy, rate, n=120, group="t", seed=0, paired=False):
    rng = random.Random(f"{policy}{seed}")
    return [
        Trial(policy, group, i if paired else None, float(rng.random() < rate)) for i in range(n)
    ]


def test_far_apart_policies_each_hold_their_rank():
    r = rank(trials("a", 0.9) + trials("b", 0.5) + trials("c", 0.1))
    assert [p.policy for p in r.rows] == ["a", "b", "c"]
    assert [p.rank_range for p in r.rows] == [(1, 1), (2, 2), (3, 3)]
    assert all(p.separated for p in r.rows[:-1])
    assert r.rows[-1].separated is None


def test_equal_policies_share_their_ranks():
    same = [float(i % 2) for i in range(120)]
    r = rank([Trial(p, "t", None, s) for p in "abc" for s in same])
    assert all(p.rank_range == (1, 3) for p in r.rows)
    assert not any(p.separated for p in r.rows[:-1])


def test_shared_slots_are_resampled_together():
    # b succeeds exactly where a does, plus 6 more: paired, the gap is clear;
    # treated as independent, it isn't.
    a = [Trial("a", "t", i, float(i % 2 == 0)) for i in range(100)]
    b = [Trial("b", "t", i, float(i % 2 == 0 or i in (1, 3, 5, 7, 9, 11))) for i in range(100)]
    paired = rank(a + b)
    loose = rank([Trial(t.policy, t.group, None, t.score) for t in a + b])
    assert paired.paired and not loose.paired
    assert paired.rows[0].separated and not loose.rows[0].separated


def test_reruns_give_the_same_numbers():
    t = trials("a", 0.6) + trials("b", 0.55)
    assert rank(t) == rank(t)


def test_policies_on_different_tasks_are_flagged():
    r = rank(trials("a", 0.6, group="x") + trials("b", 0.6, group="y"))
    assert not r.same_groups


def test_csv_with_two_policy_columns_and_blank_scores(tmp_path):
    p = tmp_path / "runs.csv"
    p.write_text("model,effort,task,score\nm,high,t1,1\nm,high,t2,0.5\nm,low,t1,\nm,low,t1,true\n")
    t, skipped = from_csv(p, ["model", "effort"], "score", group_col="task")
    assert skipped == 1
    assert [(x.policy, x.group, x.score) for x in t] == [
        ("m high", "t1", 1.0),
        ("m high", "t2", 0.5),
        ("m low", "t1", 1.0),
    ]


def ep(run, seed, ok, axis="baseline"):
    return store.Episode(run, run, "sim", "pick", seed, axis, 0.0, ok, 10, [])


def test_relia_rows_pair_on_slots_and_skip_stress_cells():
    eps = [ep("a", s, True) for s in range(5)] + [ep("b", s, s < 3) for s in range(5)]
    eps.append(ep("b", 9, False, axis="noise"))
    t = from_episodes(eps)
    assert len(t) == 10
    assert {x.policy for x in t} == {"a", "b"}
    assert rank(t).paired
