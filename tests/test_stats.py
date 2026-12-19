import random

import pytest

from relia.core.stats import (
    clustered_paired,
    compare,
    mcnemar_exact,
    newcombe_diff,
    newcombe_paired,
    norm_ppf,
    sequential_paired,
    trials_for_margin,
    trials_needed,
    wilson,
)


def test_wilson_known_values():
    # Newcombe (1998) table: 81/263 -> 0.2553 to 0.3662
    lo, hi = wilson(81, 263)
    assert lo == pytest.approx(0.2553, abs=1e-4) and hi == pytest.approx(0.3662, abs=1e-4)
    # lerobot-eval printed 49.0 to 94.3 for 8/10 (ADR-001)
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)


def test_wilson_stays_in_range_at_the_edges():
    assert wilson(10, 10)[1] == 1.0 and wilson(10, 10)[0] > 0.69
    assert wilson(0, 10)[0] == 0.0
    assert wilson(0, 0) == (0.0, 1.0)


def test_wilson_coverage_is_near_95_percent_by_simulation():
    rng = random.Random(0)
    for p in (0.5, 0.8, 0.95):
        hits = 0
        for _ in range(3000):
            k = sum(rng.random() < p for _ in range(100))
            lo, hi = wilson(k, 100)
            hits += lo <= p <= hi
        assert 0.93 <= hits / 3000 <= 0.975, p


def test_newcombe_known_value():
    # Newcombe (1998) example 10: 56/70 vs 48/80 -> difference 0.2 in 0.0524 to 0.3339
    lo, hi = newcombe_diff(48, 80, 56, 70)
    assert lo == pytest.approx(0.0524, abs=1e-3) and hi == pytest.approx(0.3339, abs=1e-3)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact(5, 5) == 1.0


def testnorm_ppf():
    assert norm_ppf(0.975) == pytest.approx(1.959964, abs=1e-6)
    assert norm_ppf(0.8) == pytest.approx(0.841621, abs=1e-6)
    assert norm_ppf(0.01) == pytest.approx(-2.326348, abs=1e-6)


def test_trials_needed_grows_as_gap_shrinks():
    assert trials_needed(0.65, 0.80) == pytest.approx(138, abs=3)  # standard power-table value
    assert trials_needed(0.80, 0.85) > trials_needed(0.65, 0.80)
    assert trials_needed(0.8, 0.8) is None
    assert trials_for_margin(0.5, 0.05) == 385


def test_compare_never_calls_better_when_interval_crosses_zero():
    a = [True] * 8 + [False] * 2
    b = [True] * 7 + [False] * 3
    v = compare(a, b, paired=True)
    assert v.decision == "can't tell yet" and v.more_trials and v.more_trials > 0


def test_compare_detects_a_clear_gap():
    a = [True] * 90 + [False] * 110
    b = [True] * 170 + [False] * 30
    v = compare(a, b, paired=False, names=("old", "new"))
    assert v.decision == "B better" and v.diff_ci[0] > 0 and v.sentence.startswith("new is better")


def test_compare_says_no_meaningful_difference_only_when_tight():
    a = [True] * 900 + [False] * 100
    b = list(a)
    assert compare(a, b, paired=True).decision == "no meaningful difference"


def test_paired_needs_equal_counts():
    with pytest.raises(ValueError):
        compare([True], [True, False], paired=True)


def test_cant_tell_sentence_names_the_leader_and_both_rates():
    a = [True] * 161 + [False] * 39  # 80.5%
    b = [True] * 147 + [False] * 53  # 73.5%
    # unpaired: sorted lists would pair every B success with an A success (14 one-way wins)
    v = compare(a, b, paired=False, names=("act", "act_replan50"))
    assert v.decision == "can't tell yet"
    assert v.sentence.startswith("Can't tell yet: act 80% vs act_replan50 74%")
    assert "act leads by 7 points" in v.sentence


def test_cant_tell_interval_is_the_leaders_gap_when_a_leads():
    # A real 100-pair race: A alone succeeded on 29 seeds, B alone on 16
    a = [True] * 29 + [False] * 16 + [True] * 29 + [False] * 26
    b = [False] * 29 + [True] * 16 + [True] * 29 + [False] * 26
    v = compare(a, b, paired=True, names=("diff", "act"))
    assert v.decision == "can't tell yet"
    lead = v.sentence.split("(95% interval ")[1].split(" points)")[0]
    assert lead == "-0.1 to +25"  # B-A was "-25 to +0": now signed as A's 13-point lead
    w = compare(b, a, paired=True, names=("act", "diff"))  # mirrored: B leads
    assert "diff leads by 13 points (95% interval -0.1 to +25 points)" in w.sentence


def test_an_interval_end_near_zero_keeps_its_side():
    from relia.core.stats import signed_points

    assert signed_points(-0.003) == "-0.3" and signed_points(0.003) == "+0.3"
    assert signed_points(0.0004) == "+0.04" and signed_points(-0.0004) == "-0.04"
    assert (
        signed_points(0.0) == "+0" and signed_points(-0.0) == "+0" and signed_points(-0.25) == "-25"
    )


def test_better_sentence_states_the_winners_lead_as_positive():
    a = [True] * 38 + [False] * 12
    b = [True] * 3 + [False] * 47
    v = compare(a, b, paired=True, names=("act", "smolvla"))
    assert v.decision == "A better"
    assert v.sentence.startswith("act is better than smolvla by 70 points (95% interval +")


def _peeking_decides(p_a: float, p_b: float, n: int, rng: random.Random) -> str:
    a = [rng.random() < p_a for _ in range(n)]
    b = [rng.random() < p_b for _ in range(n)]
    return sequential_paired(a, b, check_every=1).decision


def test_sequential_false_better_rate_stays_under_alpha_when_peeking_after_every_episode():
    # Equal policies, checked after every single pair for 400 pairs: a batch test peeked at this
    # often would call a winner far more than 5% of the time. The anytime-valid test must not.
    rng = random.Random(7)
    wrong = sum(_peeking_decides(0.8, 0.8, 400, rng) != "can't tell yet" for _ in range(1000))
    assert wrong / 1000 <= 0.05


def test_sequential_stops_early_on_a_clear_gap():
    rng = random.Random(3)
    runs = [sequential_paired(*_pair(0.55, 0.9, 400, rng), check_every=10) for _ in range(200)]
    assert sum(r.decision == "B better" for r in runs) / 200 >= 0.9
    assert sorted(r.stopped_at for r in runs)[100] <= 120  # median stop well before the budget


def _pair(p_a, p_b, n, rng):
    return [rng.random() < p_a for _ in range(n)], [rng.random() < p_b for _ in range(n)]


def test_sequential_names_the_stopping_episode_and_evidence():
    a = [True] * 40 + [False] * 40
    b = [True] * 80
    v = sequential_paired(a, b, check_every=10, names=("old", "new"))
    assert v.decision == "B better" and v.stopped_at < 80
    assert f"after {v.stopped_at} paired episodes" in v.sentence and "new is better" in v.sentence


def test_sequential_without_enough_evidence_says_cant_tell():
    v = sequential_paired([True, False] * 10, [False, True] * 10)
    assert v.decision == "can't tell yet" and v.stopped_at is None
    assert "Can't tell yet" in v.sentence


def test_paired_interval_matches_the_published_example():
    # StatsDirect's worked example (Newcombe 1998, method 10): both 20, only A 12, only B 2,
    # neither 16; A - B is 0.2 with 95% interval 0.056156 to 0.329207. relia reports B - A.
    lo, hi = newcombe_paired(20, 12, 2, 16)
    assert lo == pytest.approx(-0.329207, abs=1e-6) and hi == pytest.approx(-0.056156, abs=1e-6)


def test_paired_interval_covers_about_95_percent_and_is_narrower_than_unpaired():
    # Correlated outcomes on shared seeds, as in relia: A succeeds 80%, B 76%, same seed draws.
    rng = random.Random(11)
    covered = narrower = 0
    for _ in range(2000):
        a, b = [], []
        for _ in range(200):
            u = rng.random()
            a.append(u < 0.80)
            b.append(u < 0.76 if rng.random() < 0.8 else rng.random() < 0.76)
        both = sum(x and y for x, y in zip(a, b, strict=True))
        oa = sum(x and not y for x, y in zip(a, b, strict=True))
        ob = sum(y and not x for x, y in zip(a, b, strict=True))
        lo, hi = newcombe_paired(both, oa, ob, 200 - both - oa - ob)
        covered += lo <= -0.04 <= hi
        ulo, uhi = newcombe_diff(sum(a), 200, sum(b), 200)
        narrower += (hi - lo) < (uhi - ulo)
    assert 0.93 <= covered / 2000 <= 0.97
    assert narrower / 2000 > 0.95


def test_paired_compare_uses_the_paired_interval():
    a = [True] * 140 + [True] * 30 + [False] * 10 + [False] * 20
    b = [True] * 140 + [False] * 30 + [True] * 10 + [False] * 20
    v = compare(a, b, paired=True)
    assert v.diff_ci == pytest.approx(newcombe_paired(140, 30, 10, 20))
    assert v.decision == "A better"  # 30 vs 10 discordant: the paired interval excludes zero


def test_paired_episodes_needed_reaches_80_percent_power_and_is_smaller():
    # Connor (1987): with 16% of seeds solved by A alone and 10% by B alone, a paired test needs
    # far fewer episodes than an unpaired one for the same 6-point gap.
    from relia.core.stats import trials_needed_paired

    n = trials_needed_paired(0.16, 0.10)
    assert n < trials_needed(0.80, 0.74)
    rng = random.Random(5)
    hits = 0
    for _ in range(1000):
        oa = ob = 0
        for _ in range(n):
            u = rng.random()
            oa += u < 0.16
            ob += 0.16 <= u < 0.26
        hits += mcnemar_exact(oa, ob) < 0.05
    assert 0.74 <= hits / 1000 <= 0.88
    assert trials_needed_paired(0.1, 0.1) is None


def test_cant_tell_on_paired_runs_quotes_the_paired_episodes_needed():
    from relia.core.stats import trials_needed_paired

    a = [True] * 140 + [True] * 16 + [False] * 10 + [False] * 34
    b = [True] * 140 + [False] * 16 + [True] * 10 + [False] * 34
    v = compare(a, b, paired=True)
    assert v.decision == "can't tell yet"
    assert v.more_trials == trials_needed_paired(16 / 200, 10 / 200) - 200


def _clustered_runs(rng, starts, repeats):
    """Paired runs that replay `starts` starting states `repeats` times each, as on LIBERO, where
    the seed picks none: each state is nearly always solved or nearly always failed, and the change
    rescues some failed states (30%) and leaves the rest alone. True gap: 0.5 * 0.3 * 0.9."""
    a, b, clusters = [], [], []
    for s in range(starts):
        pa = rng.choice((0.05, 0.95))
        pb = 0.95 if pa < 0.5 and rng.random() < 0.3 else pa
        for _ in range(repeats):
            u = rng.random()
            a.append(u < pa)
            b.append(u < pb)
            clusters.append(s)
    return a, b, clusters


def _counts(a, b):
    both = sum(x and y for x, y in zip(a, b, strict=True))
    oa = sum(x and not y for x, y in zip(a, b, strict=True))
    ob = sum(y and not x for x, y in zip(a, b, strict=True))
    return both, oa, ob, len(a) - both - oa - ob


def test_repeated_starting_states_widen_the_paired_interval_to_keep_95_percent():
    # Found on the LIBERO runs (2026-11-18): repeat chunks replayed the same starting states, so
    # the paired interval treated 1600 episodes as independent and came out ~1.6x too narrow.
    truth = 0.5 * 0.3 * 0.9
    rng = random.Random(7)
    naive = clustered = wider = 0
    for _ in range(1000):
        a, b, clusters = _clustered_runs(rng, starts=40, repeats=8)
        lo, hi = newcombe_paired(*_counts(a, b))
        clo, chi, deff = clustered_paired(a, b, clusters)
        naive += lo <= truth <= hi
        clustered += clo <= truth <= chi
        wider += deff > 1 and chi - clo > hi - lo
    assert naive / 1000 < 0.85  # the episode-level interval misses far too often
    assert 0.92 <= clustered / 1000 <= 0.97
    assert wider / 1000 > 0.95


def test_compare_clusters_on_repeated_starting_states_and_scales_episodes_needed():
    a = [True, False, True, True] * 50
    b = [True, True, True, True] * 50
    clusters = [i // 4 for i in range(200)]  # 50 starting states, 4 episodes each
    plain = compare(a, b, paired=True)
    v = compare(a, b, paired=True, clusters=clusters)
    lo, hi, _ = clustered_paired(a, b, clusters)
    assert v.diff_ci == pytest.approx((lo, hi))
    unique = compare(a, b, paired=True, clusters=list(range(200)))  # no repeats: unchanged
    assert unique.diff_ci == pytest.approx(plain.diff_ci)


def test_the_report_cell_keeps_an_interval_end_near_zero_on_its_side():
    from relia.core.report import _verdict_detail
    from relia.core.stats import Verdict

    v = Verdict("can't tell yet", -0.13, (-0.255, 0.001), 0.07, 107, "")
    cell = _verdict_detail(v, "aug", "act")
    assert "act − aug: -26 to +0.1" in cell  # was "-26 to +0": the side of zero lost
