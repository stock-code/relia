"""check-demos names a recording timer when the cut-off demos all stop at the same step count."""

import numpy as np
from test_demos import NAMES, demo

from relia.checks.demos import check, joint_table, to_dict


def test_fixed_length_cutoffs_name_the_ceiling():
    rng = np.random.default_rng(2)
    r = check([demo(x, 20, rng, settle=False, steps=600) for x in range(4, 56, 2)], NAMES)
    assert r.ends_moving == 1.0
    assert "600-step ceiling" in r.sentence and "episode_time_s" in r.sentence
    assert to_dict(r)["moving_at_max_length"] == len(r.moving_episodes) == r.n
    assert "all 600 steps" in joint_table(r)


def test_varied_lengths_cut_mid_move_claim_no_timer():
    rng = np.random.default_rng(3)
    demos = [
        demo(x, 20, rng, settle=False, steps=40 + 3 * i) for i, x in enumerate(range(4, 56, 2))
    ]
    r = check(demos, NAMES)
    assert r.ends_moving >= 0.5 and "still moving" in r.sentence
    assert r.ends_moving >= 0.5 and "still moving" in r.sentence and "ceiling" not in r.sentence
    assert to_dict(r)["moving_at_max_length"] == 1
    assert f"lengths {r.lengths[0]}-{r.lengths[1]} steps" in joint_table(r)


def test_clean_demos_still_show_their_lengths_in_the_table():
    rng = np.random.default_rng(0)
    r = check([demo(x, 20, rng) for x in range(4, 56, 2)], NAMES)
    assert r.ends_moving < 0.5 and "all 75 steps" in joint_table(r)
    assert to_dict(r)["moving_at_max_length"] == 0


def test_one_cut_demo_at_the_longest_length_is_not_a_timer():
    # 2 cut-off demos, one of them the longest: one demo is no evidence of a ceiling
    rng = np.random.default_rng(4)
    settled = [demo(x, 20, rng, steps=60) for x in (4, 20)]  # 75 steps each
    cut = [demo(50, 20, rng, settle=False, steps=60), demo(52, 20, rng, settle=False, steps=90)]
    r = check(settled + cut, NAMES)
    assert len(r.moving_episodes) == 2 and r.moving_at_max_length == 1
    assert r.ends_moving >= 0.5 and "still moving" in r.sentence and "ceiling" not in r.sentence


def test_a_few_demos_cut_by_the_timer_are_named_even_below_half():
    # Seen on a public SO-101 set: 9/75 demos end moving, all 9 at exactly the longest length,
    # and the sentence said "No contradictions or cut-off endings found".
    rng = np.random.default_rng(5)
    settled = [demo(x, 20, rng, steps=30 + i) for i, x in enumerate(range(4, 56, 2))]  # <= 70 steps
    cut = [demo(x, 20, rng, settle=False, steps=80) for x in (10, 30, 50)]  # 80: the longest
    r = check(settled + cut, NAMES)
    assert r.ends_moving < 0.5 and r.moving_at_max_length == 3 == len(r.moving_episodes)
    assert "No " not in r.sentence
    assert f"3/{r.n}" in r.sentence and "episode_time_s" in r.sentence
    assert f"{r.lengths[1]} steps" in r.sentence


def test_below_half_one_cut_demo_at_the_longest_length_stays_silent():
    rng = np.random.default_rng(6)
    settled = [demo(x, 20, rng, steps=30 + i) for i, x in enumerate(range(4, 56, 2))]
    r = check([*settled, demo(30, 20, rng, settle=False, steps=80)], NAMES)
    assert r.moving_at_max_length == 1 and "episode_time_s" not in r.sentence


def test_below_half_the_timer_note_names_only_the_episodes_at_the_ceiling():
    rng = np.random.default_rng(7)
    settled = [demo(x, 20, rng, steps=30 + i) for i, x in enumerate(range(4, 56, 2))]
    cut = [demo(x, 20, rng, settle=False, steps=s) for x, s in ((10, 80), (30, 80), (50, 60))]
    r = check(settled + cut, NAMES)
    assert r.moving_at_max_length == 2 and len(r.moving_episodes) == 3
    assert "(episodes 26, 27)" in r.sentence  # not 28, which stopped at 60 steps


def test_a_few_cut_off_demos_without_a_ceiling_are_counted_not_denied():
    # A public SO-101 set: 31/155 demos end moving at many lengths; the sentence said
    # "No contradictions or cut-off endings found".
    rng = np.random.default_rng(8)
    settled = [demo(x, 20, rng, steps=30 + i) for i, x in enumerate(range(4, 56, 2))]
    cut = [demo(x, 20, rng, settle=False, steps=s) for x, s in ((10, 50), (30, 52), (50, 54))]
    r = check(settled + cut, NAMES)
    assert r.ends_moving < 0.5 and r.moving_at_max_length == 0
    assert "cut-off endings found" not in r.sentence and "No contradictions" in r.sentence
    assert f"3/{r.n}" in r.sentence and "still moving" in r.sentence
    assert "episode_time_s" not in r.sentence and "exits 1" in r.sentence
