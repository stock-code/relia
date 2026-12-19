"""The demo checker on synthetic demos (no lerobot, no simulator)."""

import numpy as np
import pytest

from relia.checks.demos import Demo, check
from relia.core.stats import newcombe_diff, wilson

NAMES = ["shoulder_pan.pos", "wrist_roll.pos", "gripper.pos"]


def scene(x, rng):
    """A first frame: a bright 4x4 'box' at column x on a dark table, plus a little noise."""
    f = rng.normal(0, 1, (32, 64))
    f[12:16, x : x + 4] += 200
    return f


def demo(x, roll, rng, settle=True, steps=60):
    t = np.linspace(0, 1, steps)[:, None]
    move = np.hstack([x * t, roll * t, 100 * (t > 0.5)])
    if settle:  # hold the final pose for a while, as a finished demo does
        move = np.vstack([move, np.repeat(move[-1:], 15, 0)])
    return Demo(scene(x, rng), move)


def test_consistent_demos_that_settle_pass():
    rng = np.random.default_rng(0)
    r = check([demo(x, 20, rng) for x in range(4, 56, 2)], NAMES)
    assert not r.contradictory and r.ends_moving < 0.5
    assert r.sentence.startswith("No contradictions")


def test_the_same_scene_with_opposite_wrist_turns_is_contradictory():
    rng = np.random.default_rng(1)
    demos = [demo(x, 150 if i % 2 else -150, rng) for i, x in enumerate(range(4, 56, 2))]
    r = check(demos, NAMES)
    assert [jc.name for jc in r.contradictory] == ["wrist_roll.pos"]
    assert r.contradictory[0].worst >= 250
    assert "wrist_roll.pos in" in r.sentence
    # both fixes: one way per scene, or a policy that commits to one of several (finding 10)
    assert "choose one way" in r.sentence and "diffusion" in r.sentence
    assert "may not help" in r.sentence  # one 300-demo set got worse, the other tied


def test_demos_cut_off_mid_move_are_flagged():
    rng = np.random.default_rng(2)
    r = check([demo(x, 20, rng, settle=False) for x in range(4, 56, 2)], NAMES)
    assert r.ends_moving == 1.0 and "still moving" in r.sentence


def test_a_handful_of_different_scenes_is_not_judged_contradictory():
    # 3 demos of 3 placements have no look-alikes to disagree with (a sim test records 3)
    rng = np.random.default_rng(6)
    r = check([demo(x, roll, rng) for x, roll in ((4, -150), (28, 0), (52, 150))], NAMES)
    assert not r.contradictory and r.sentence.startswith("No contradictions")


def test_too_few_demos_to_compare():
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError):
        check([demo(4, 0, rng), demo(8, 0, rng)], NAMES)


def wide_demo(x, roll, rng, steps=60):
    """A box at column x of a wide table, so hundreds of demos can sit close together. The
    wrist turns early and holds the turn, as a demonstrator lining up a grip does."""
    f = rng.normal(0, 1, (32, 320))
    f[12:16, x : x + 4] += 200
    t = np.linspace(0, 1, steps)[:, None]
    move = np.hstack([0 * t, roll * np.minimum(1, t / 0.3), 100 * (t > 0.5)])
    return Demo(f, np.vstack([move, np.repeat(move[-1:], 15, 0)]))


def test_a_dense_flip_is_contradictory():
    # A square box seen from above: the grip turn runs -54..+54, and near either end both faces
    # are about as good, so the demonstrator turns one way or the other for the same view. In a
    # dense set each demo's single nearest neighbour is often on its own side, which hid this
    # (300 demos of our simulated SO-101 that cost a policy 18 points passed).
    rng = np.random.default_rng(4)
    demos = []
    for x in range(0, 310):
        roll = (x * 1.8) % 108 - 54
        if abs(roll) > 40 and rng.random() < 0.5:  # either face will do
            roll -= np.sign(roll) * 90
        demos.append(wide_demo(x, roll, rng))
    r = check(demos, NAMES)
    assert [jc.name for jc in r.contradictory] == ["wrist_roll.pos"]


def test_a_wide_but_smooth_turn_is_not_contradictory():
    # Turns from -150 to +160 across the table, changing a little between neighbouring scenes.
    rng = np.random.default_rng(5)
    r = check([wide_demo(x, x - 150.0, rng) for x in range(0, 310)], NAMES)
    assert not r.contradictory, r.sentence


def test_action_names_from_a_list_a_nested_dict_or_nothing():
    from relia.checks.demos import action_names

    assert action_names(["a.pos", "b.pos"], 2) == ["a.pos", "b.pos"]
    assert action_names({"motors": ["a.pos", "gripper.pos"]}, 2) == ["a.pos", "gripper.pos"]
    assert action_names(None, 3) == ["joint_0", "joint_1", "joint_2"]
    assert action_names(["only_one"], 3) == ["joint_0", "joint_1", "joint_2"]  # wrong length


def test_radian_scale_actions_get_a_units_warning_not_a_clean_pass():
    rng = np.random.default_rng(0)
    demos = [demo(x, 20, rng) for x in range(4, 56, 2)]
    for d in demos:
        d.actions = d.actions.copy()
        d.actions[:, :2] = np.deg2rad(d.actions[:, :2]) / 30  # joints within about 0.03 rad
    r = check(demos, NAMES)
    assert r.units_note and "degrees" in r.units_note
    assert not r.sentence.startswith("No contradictions")
    assert r.units_note in r.sentence


def test_degree_scale_actions_get_no_units_warning():
    rng = np.random.default_rng(0)
    r = check([demo(x, 20, rng) for x in range(4, 56, 2)], NAMES)
    assert r.units_note == ""


def test_units_warning_when_unnamed_gripper_runs_0_to_100():
    rng = np.random.default_rng(0)
    demos = [demo(x, 20, rng) for x in range(4, 56, 2)]
    for d in demos:
        d.actions = d.actions.copy()
        d.actions[:, :2] = np.deg2rad(d.actions[:, :2]) / 30  # radians; gripper still 0..100
    r = check(demos, ["joint_0", "joint_1", "joint_2"])  # no names in the metadata
    assert r.units_note


def test_a_main_gripper_is_judged_as_a_gripper():
    rng = np.random.default_rng(0)
    r = check([demo(x, 20, rng) for x in range(4, 56, 2)], ["a.pos", "b.pos", "main_gripper"])
    assert not r.contradictory and r.units_note == ""


def paced(x, rng, wait, hold=0, close_at=0.5, grip=0.3, steps=60):
    """A human-paced demo: reach, grip, carry, release, after a pause of `wait` steps at the start
    and `hold` steps with the gripper still open before it closes (people hesitate)."""
    t = np.linspace(0, 1, steps)[:, None]
    move = np.hstack([x * t, 20 * t, 100 * ((t > close_at) & (t < close_at + grip))])
    k = int(np.argmax(move[:, 2] > 0)) if close_at <= 1 else steps
    parts = [np.repeat(move[:1], wait, 0), move[:k], np.repeat(move[k - 1 : k], hold, 0)]
    move = np.vstack([*parts, move[k:], np.repeat(move[-1:], 15, 0)])
    return Demo(scene(x, rng), move)


def test_the_same_moves_at_different_paces_are_not_contradictory():
    # two operators: one quick, one who pauses 200 steps before starting and before gripping.
    # The old time-based comparison flagged the gripper in 50% of these demos.
    rng = np.random.default_rng(0)
    demos = [
        paced(x, rng, wait=0 if i % 2 else 200, hold=0 if i % 2 else 200, close_at=0.3)
        for i, x in enumerate(range(4, 56, 2))
    ]
    r = check(demos, NAMES)
    assert not r.contradictory, r.sentence


def test_a_gripper_that_never_closes_in_half_the_demos_is_still_contradictory():
    rng = np.random.default_rng(0)
    demos = [
        paced(x, rng, wait=10, close_at=0.5 if i % 2 else 2.0, grip=1.0)
        for i, x in enumerate(range(4, 56, 2))
    ]
    r = check(demos, NAMES)
    assert [jc.name for jc in r.contradictory] == ["gripper.pos"]


def two_grip(share, rng):
    """Demos of one scene layout where `share` of them turn the wrist the other way."""
    xs = list(range(4, 56, 2))
    flip = set(range(0, len(xs), round(1 / share))) if share else set()
    return [demo(x, -150 if i in flip else 150, rng) for i, x in enumerate(xs)]


def test_the_joint_table_shows_every_joint_flagged_or_not():
    from relia.checks.demos import joint_table

    r = check(two_grip(0.5, np.random.default_rng(2)), NAMES)
    table = joint_table(r)
    for jc in r.joints:  # every joint as k/n with its interval, not only the flagged one
        k = round(jc.share * r.n)
        lo, hi = wilson(k, r.n)
        assert jc.name in table and f"{k}/{r.n} ({lo:.0%}-{hi:.0%})" in table
    flagged = [line for line in table.splitlines() if "flagged" in line]
    assert len(flagged) == 1 and "wrist_roll.pos" in flagged[0]
    assert "ending mid-motion" in table


def test_too_few_demos_for_a_joint_table_says_so():
    from relia.checks.demos import joint_table

    rng = np.random.default_rng(3)
    r = check([demo(x, 20, rng) for x in (4, 20, 40)], NAMES)
    assert "too few demos" in joint_table(r)


def test_compare_gives_each_joints_share_before_and_after():
    from relia.checks.demos import compare

    rng = np.random.default_rng(4)
    before, after = check(two_grip(0.5, rng), NAMES), check(two_grip(0, rng), NAMES)
    out = compare(before, after, ("two grips", "one grip"))
    line = next(x for x in out.splitlines() if "wrist_roll.pos" in x)
    b, a = (next(j for j in r.joints if j.name == "wrist_roll.pos") for r in (before, after))
    kb, ka = round(b.share * before.n), round(a.share * after.n)
    lo, hi = newcombe_diff(kb, before.n, ka, after.n)
    assert f"{kb}/{before.n} -> {ka}/{after.n}" in line
    assert (
        f"{100 * (ka / after.n - kb / before.n):+.0f} pts ({100 * lo:+.0f} to {100 * hi:+.0f})"
        in line
    )
    assert "clearly fewer" in line  # the interval excludes 0
    pan = next(x for x in out.splitlines() if "shoulder_pan.pos" in x)
    assert "no clear change" in pan
    assert "two grips" in out and "one grip" in out
    assert "ending mid-motion" in out


def test_compare_refuses_datasets_with_different_joints():
    from relia.checks.demos import compare

    rng = np.random.default_rng(5)
    a = check(two_grip(0.5, rng), NAMES)
    b = check(two_grip(0.5, rng), ["shoulder_pan.pos", "elbow_flex.pos", "gripper.pos"])
    with pytest.raises(ValueError, match=r"wrist_roll\.pos"):
        compare(a, b)


def test_a_rounded_ten_percent_is_shown_as_a_count():
    from relia.checks.demos import Checked, JointCheck, joint_table

    jc = JointCheck("wrist_roll.pos", 2 / 21, 120.0, (0, 1))  # 9.5%: under the 10% flag
    r = Checked(21, 5, [jc], [], 0.0, (60, 60), "")
    line = joint_table(r).splitlines()[0]
    assert "2/21" in line and "flagged" not in line


def test_flagged_joints_name_their_episodes_worst_first():
    rng = np.random.default_rng(6)
    xs = list(range(4, 56, 2))
    odd = {3, 11, 19}  # these turn the wrist the other way; the rest agree
    demos = [demo(x, -150 if i in odd else 150, rng) for i, x in enumerate(xs)]
    r = check(demos, NAMES)
    roll = next(j for j in r.joints if j.name == "wrist_roll.pos")
    assert set(odd) <= set(roll.episodes)
    assert len(roll.episodes) == round(roll.share * r.n)
    pan = next(j for j in r.joints if j.name == "shoulder_pan.pos")
    assert pan.episodes == ()
    assert "episodes " in r.sentence and str(roll.episodes[0]) in r.sentence


def test_cut_off_episodes_are_listed_and_settled_ones_are_not():
    rng = np.random.default_rng(7)
    xs = list(range(4, 56, 2))
    cut = {2, 9}
    demos = [demo(x, 20, rng, settle=i not in cut) for i, x in enumerate(xs)]
    r = check(demos, NAMES)
    assert set(r.moving_episodes) == cut
    clean = check([demo(x, 20, rng) for x in xs], NAMES)
    assert clean.moving_episodes == ()


def test_to_dict_is_json_with_every_episode_list():
    import json

    from relia.checks.demos import to_dict

    rng = np.random.default_rng(8)
    r = check(two_grip(0.5, rng), NAMES)
    d = json.loads(json.dumps(to_dict(r)))
    assert d["n"] == r.n and d["moving_episodes"] == list(r.moving_episodes)
    roll = next(j for j in d["joints"] if j["name"] == "wrist_roll.pos")
    assert roll["episodes"] and roll["flagged"] is True
    assert roll["far"] == len(roll["episodes"]) and roll["interval"][0] <= roll["share"]


def test_listed_episodes_come_with_how_often_they_were_the_odd_ones():
    # finding 15: on other30, 22 of the 45 episodes listed on wrist_roll took the other grip; the
    # rest were usual-grip demos, so the list is where to look, not what to delete
    from relia.checks.demos import EPISODES_NOTE, joint_table, to_dict

    rng = np.random.default_rng(8)
    r = check(two_grip(0.5, rng), NAMES)
    assert "22 of the 45" in EPISODES_NOTE and "15 of the 37" in EPISODES_NOTE
    assert "not a list to delete" in EPISODES_NOTE
    assert r.sentence.count(EPISODES_NOTE) == 1
    assert EPISODES_NOTE not in joint_table(r)  # check-demos prints the sentence, then the table
    assert to_dict(r)["episodes_note"] == EPISODES_NOTE


def test_a_table_listing_unflagged_episodes_carries_the_note_itself():
    from relia.checks.demos import EPISODES_NOTE, Checked, JointCheck, joint_table

    jc = JointCheck("wrist_roll.pos", 2 / 21, 120.0, (0, 1), (4, 9))  # listed, under the flag
    r = Checked(21, 5, [jc], [], 0.0, (60, 60), "No contradictions or cut-off endings found.")
    assert joint_table(r).splitlines()[-1].strip() == EPISODES_NOTE


def test_no_note_when_no_episode_is_listed():
    from relia.checks.demos import EPISODES_NOTE, joint_table

    rng = np.random.default_rng(7)
    clean = check([demo(x, 20, rng) for x in range(4, 56, 2)], NAMES)
    assert EPISODES_NOTE not in clean.sentence and EPISODES_NOTE not in joint_table(clean)


def test_each_joint_reports_its_action_range_and_core_spread():
    from relia.checks.demos import joint_table, to_dict

    demos = two_grip(0.5, np.random.default_rng(5))
    r = check(demos, NAMES)
    acts = np.concatenate([d.actions for d in demos])
    for j, jc in enumerate(r.joints):
        assert jc.span == pytest.approx((acts[:, j].min(), acts[:, j].max()))
        assert jc.core_span == pytest.approx(tuple(np.percentile(acts[:, j], [5, 95])))
    pan = next(x for x in joint_table(r).splitlines() if "shoulder_pan.pos" in x)
    lo, hi = r.joints[0].span
    assert f"range {lo:.0f} to {hi:.0f}" in pan
    d = to_dict(r)["joints"][0]
    assert d["range"] == pytest.approx([lo, hi]) and len(d["p05_p95"]) == 2
    import json

    json.dumps(to_dict(r))  # plain floats


def _shifted(dx, rng):
    """Demos whose shoulder_pan moves `dx` further one way (corrections recorded off to a side)."""
    out = []
    for i, x in enumerate(range(4, 56, 2)):
        d = demo(x, 150, rng)
        a = d.actions.copy()
        a[:, 0] = (
            -61
            + 41 * (a[:, 0] / a[:, 0].max())
            + (dx if i % 3 == 0 else 0) * (1 - a[:, 0] / a[:, 0].max())
        )
        out.append(Demo(d.first_frame, a))
    return out


def test_compare_names_a_joint_whose_range_moved_and_stays_quiet_otherwise():
    from relia.checks.demos import compare, range_shifts

    rng = np.random.default_rng(6)
    base, skewed = check(_shifted(0, rng), NAMES), check(_shifted(-26, rng), NAMES)
    shifts = range_shifts(base, skewed)
    assert [s["name"] for s in shifts] == ["shoulder_pan.pos"]
    assert shifts[0]["a"] == pytest.approx([-61, -20]) and shifts[0]["b"][0] == pytest.approx(-87)
    out = compare(base, skewed, ("demos", "with corrections"))
    line = next(x for x in out.splitlines() if "range" in x and "shoulder_pan.pos" in x)
    assert "-61 to -20 -> -87 to -20" in line
    assert range_shifts(base, check(_shifted(0, rng), NAMES)) == []


def test_a_narrower_range_is_said_as_narrower_not_outside():
    from relia.checks.demos import compare

    rng = np.random.default_rng(7)
    wide, narrow = check(_shifted(-26, rng), NAMES), check(_shifted(0, rng), NAMES)
    line = next(x for x in compare(wide, narrow, ("A", "B")).splitlines() if "range" in x)
    assert "covers less" in line and "outside" not in line


def test_a_range_shift_names_the_episodes_outside_the_first_range():
    from relia.checks.demos import compare, range_shifts

    rng = np.random.default_rng(8)
    base, skewed = check(_shifted(0, rng), NAMES), check(_shifted(-26, rng), NAMES)
    eps = range_shifts(base, skewed)[0]["episodes"]
    assert sorted(eps) == list(range(0, skewed.n, 3))  # every third demo was recorded off-side
    line = next(x for x in compare(base, skewed).splitlines() if "range" in x)
    assert "episodes 0, 3, 6, 9, 12 and" in line


def test_two_halves_of_one_collection_are_not_called_a_clear_shift():
    """min and max grow with every episode, so two random halves of one collection differ by
    more than 10 degrees most of the time (87 of 120 splits of six public SO-101 sets): only a
    reach random splits rarely give is called clear."""
    from relia.checks.demos import compare, range_shifts

    rng = np.random.default_rng(9)
    xs = rng.permutation(np.arange(4, 56, 1))
    demos = [demo(int(x), float(rng.normal(0, 60)), rng) for x in xs]  # spread-out wrist turns
    a, b = check(demos[::2], NAMES), check(demos[1::2], NAMES)
    shifts = range_shifts(a, b)
    assert shifts and not any(s["clear"] for s in shifts)  # ranges differ, but as spread
    assert all(0.01 <= s["p"] <= 1 for s in shifts)
    assert "random splits" in compare(a, b)


def test_a_batch_recorded_off_to_one_side_is_a_clear_shift():
    from relia.checks.demos import range_shifts

    rng = np.random.default_rng(10)
    base, skewed = check(_shifted(0, rng), NAMES), check(_shifted(-26, rng), NAMES)
    (s,) = range_shifts(base, skewed)
    assert s["clear"] and s["p"] < 0.01


def test_range_shifts_without_per_demo_spans_never_claims_a_clear_shift():
    from relia.checks.demos import Checked, JointCheck, range_shifts

    a = Checked(5, 4, [JointCheck("shoulder_pan.pos", 0, 0, (0, 1), span=(-60, -20))], [], 0,
                (10, 10), "")  # fmt: skip
    b = Checked(5, 4, [JointCheck("shoulder_pan.pos", 0, 0, (0, 1), span=(-90, -20))], [], 0,
                (10, 10), "")  # fmt: skip
    (s,) = range_shifts(a, b)
    assert not s["clear"] and s["episodes"] == []
    from relia.checks.demos import compare

    assert "nan" not in compare(a, b)


def test_an_interval_end_just_below_zero_stays_below_it():
    from relia.checks.demos import _keep_side

    assert _keep_side(-0.04) == -0.04 and _keep_side(0.04) == 0.04
    assert _keep_side(0.0) == 0.0 and _keep_side(-12.34) == -12.3
