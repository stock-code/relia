"""Metadata findings that fired on real public datasets (500 from the Hub, 23 Dec 2026) and were
wrong or misexplained. lerobot normalizes cameras, observation.* and the exact "action" key only."""

import pytest
from test_demos_stats import _meta, _stat

from relia.checks.dataset_stats import audit, audit_groot


def _add(key, std, shape=None, names=None, **st):
    info, stats = _meta()
    info["features"][key] = {"dtype": "float32", "shape": shape or [len(std)], "names": names}
    stats[key] = {**_stat(std), **st}
    return info, stats


def _found(info, stats):
    return [(f["issue"], f["feature"], f["name"]) for f in audit(info, stats)]


NOT_NORMALIZED = ["success", "next.reward", "discount", "camera_extrinsics.wrist_left",
                  "object_color.blue_cup", "labels.hand_pose", "action.pivot",
                  "observation.environment_state"]  # fmt: skip


@pytest.mark.parametrize("key", NOT_NORMALIZED)
def test_a_column_lerobot_never_normalizes_is_not_a_trap(key):
    info, stats = _add(key, [0.0])
    assert _found(info, stats) == []
    info, stats = _add(key, [1.0], q01=[3.0], q99=[3.0])
    assert _found(info, stats) == []
    del stats[key]
    assert _found(info, stats) == []


def test_every_observation_vector_is_still_checked():
    assert _found(*_add("observation.velocity", [0.0])) == [
        ("near_zero_std", "observation.velocity", "joint_0")
    ]


@pytest.mark.parametrize("name", ["pad", "zero0", "padding_1"])
def test_named_padding_that_is_always_zero_is_not_a_trap(name):
    info, stats = _add("observation.x", [1.0, 0.0], names=["a", name], min=[-1, 0], max=[1, 0])
    assert _found(info, stats) == []
    stats["observation.x"]["mean"][1] = 4.0  # not padding: a constant that isn't zero
    assert _found(info, stats) == [("near_zero_std", "observation.x", name)]


def test_an_idle_joint_at_zero_is_not_taken_for_padding():
    info, stats = _add("observation.x", [1.0, 0.0], names=["a", "x.vel"], min=[-1, 0], max=[1, 0])
    assert _found(info, stats) == [("near_zero_std", "observation.x", "x.vel")]


def test_an_idle_action_joint_says_the_policy_cannot_move_it():
    # actions are un-normalized at rollout (output * std + mean): nothing blows up
    info, stats = _meta()
    stats["action"]["std"][0] = 0.0
    (f,) = audit(info, stats)
    assert (f["issue"], f["name"]) == ("near_zero_std", "shoulder_pan.pos")
    assert "can't move it" in f["text"] and "becomes huge" not in f["text"]


def test_a_feature_with_rows_and_columns():
    # lerobot keeps one stat per last dimension, and names may name the axes
    info, stats = _add("observation.waypoints", [1.0, 1.0], shape=[10, 2], names=["way", "points"])
    assert _found(info, stats) == []
    info, stats = _add("observation.waypoints", [1.0] * 3, shape=[10, 2])
    assert _found(info, stats) == [("stats_shape_mismatch", "observation.waypoints", "std")]


CAM = "observation.images.front"


def _camera(std, q10, q90, lo=0.0, hi=1.0):
    info, stats = _meta()

    def chan(v):
        return [[[x]] for x in (v if isinstance(v, list) else [v] * 3)]

    stats[CAM] = {"mean": chan(0.45), "std": chan(std), "min": chan(lo), "max": chan(hi),
                  "q10": chan(q10), "q90": chan(q90), "count": [100]}  # fmt: skip
    return info, stats


@pytest.mark.parametrize("std", [0.0, 0.004, [0.004, 0.02, 0.01]])
def test_a_camera_std_its_own_quantiles_rule_out(std):
    # 10% of pixels lie below q10 and 10% above q90, so std >= 0.22 * (q90 - q10)
    info, stats = _camera(std, 0.1, 0.8)
    (f,) = audit(info, stats)
    assert (f["issue"], f["feature"]) == ("impossible_camera_std", CAM)
    assert "#3697" in f["text"] and "use_imagenet_stats=false" in f["text"]
    assert "blank" not in f["text"]


@pytest.mark.parametrize("std", [[float("nan"), 0.0, 0.0], [0.0, 0.0, float("nan")]])
def test_a_camera_std_with_nan_is_only_broken_stats(std):
    assert [f["issue"] for f in audit(*_camera(std, 0.1, 0.8))] == ["bad_stats"]


def test_the_least_possible_std_is_claimed_for_one_episode_only():
    (f,) = audit(*_camera(0.004, 0.1, 0.8))
    assert "within an episode the least possible is 0.22" in f["text"]


@pytest.mark.parametrize("std,q10,q90", [(0.2, 0.1, 0.8), (0.05, 0.1, 0.8), (0.03, 0.40, 0.48)])
def test_a_plausible_camera_std_is_clean(std, q10, q90):
    assert audit(*_camera(std, q10, q90)) == []


def test_a_really_blank_camera_is_still_called_blank():
    info, stats = _camera(0.0, 0.0, 0.0, hi=0.0)
    (f,) = audit(info, stats)
    assert f["issue"] == "blank_camera_stats"


def test_a_camera_without_stats_says_when_it_matters():
    info, stats = _meta()
    del stats[CAM]
    (f,) = audit(info, stats)
    assert f["issue"] == "missing_stats" and "use_imagenet_stats=false" in f["text"]


def test_a_groot_dimension_outside_every_slice_is_not_checked():
    st = {**_stat([1.0, 0.0, 1.0]), "q01": [-1.0, 0.0, -1.0], "q99": [1.0, 0.0, 1.0]}
    stats = {"observation.state": st, "action": _stat([1.0])}
    modality = {"state": {"arm": {"start": 0, "end": 1}, "grip": {"start": 2, "end": 3}},
                "action": {"arm": {"start": 0, "end": 1}}}  # fmt: skip
    assert audit_groot(stats, modality) == []
    modality["state"]["arm"]["end"] = 2
    assert [f["name"] for f in audit_groot(stats, modality)] == ["state.arm[1]"]


def test_equal_quantiles_no_longer_cite_an_unrelated_issue():
    info, stats = _add("observation.x", [1.0], q01=[3.0], q99=[3.0])
    (f,) = audit(info, stats)
    assert f["issue"] == "flat_quantiles" and "#5716" not in f["text"]


# GR00T (finding 20): its normalizers mask a dimension whose range is zero (N1 to N1.7 and main,
# normalize_values_minmax and Normalizer), so nothing is ever divided by it.


def _groot(**changes):
    """audit_groot on one state and one action part of 3 dimensions; CHANGES replace fields as
    state_std=[...], action_min=[...] and so on."""
    fields = {"mean": 0.0, "std": 0.5, "min": -1.0, "max": 1.0, "q01": -0.9, "q99": 0.9}
    stats = {c: {f: [v] * 3 for f, v in fields.items()} for c in ("observation.state", "action")}
    for key, v in changes.items():
        kind, field = key.split("_")
        stats["observation.state" if kind == "state" else kind][field] = v
    modality = {k: {"arm": {"start": 0, "end": 3}} for k in ("state", "action")}
    return audit_groot(stats, modality)


def _still(kind, value=0.3, std=0.0):
    ends = {f"{kind}_{f}": [v, v, value] for f, v in
            (("min", -1.0), ("q01", -0.9), ("max", 1.0), ("q99", 0.9))}  # fmt: skip
    return {**ends, f"{kind}_std": [0.5, 0.5, std]}


def test_a_groot_state_that_never_moves_is_no_trap():
    assert _groot(**_still("state")) == []
    # the same value every frame, with a std of rounding error, as a running sum leaves it
    assert _groot(**_still("state", std=2.4e-8)) == []


def test_a_groot_action_that_never_moves_says_the_policy_cannot_move_it():
    (f,) = _groot(**_still("action"))
    assert (f["issue"], f["name"]) == ("near_zero_std", "action.arm[2]")
    assert "can't move it" in f["text"] and "Fine if it should stay still" in f["text"]
    assert "huge" not in f["text"] and "divides" not in f["text"]


def test_a_groot_dimension_that_barely_moves_is_still_flagged():
    for kind in ("state", "action"):
        (f,) = _groot(**{f"{kind}_std": [0.5, 0.5, 2e-6], f"{kind}_min": [-1.0, -1.0, 0.3],
                         f"{kind}_max": [1.0, 1.0, 0.30001], f"{kind}_q01": [-0.9, -0.9, 0.3],
                         f"{kind}_q99": [0.9, 0.9, 0.30001]})  # fmt: skip
        assert f["issue"] == "near_zero_std" and "clip" in f["text"], f


def test_a_groot_dimension_that_moves_in_few_frames_is_lost_by_percentiles():
    for kind, says in (("state", "never sees it move"), ("action", "can't make")):
        (f,) = _groot(**{f"{kind}_q01": [-0.9, -0.9, 0.3], f"{kind}_q99": [0.9, 0.9, 0.3]})
        assert f["issue"] == "flat_quantiles" and says in f["text"], f
        assert "huge" not in f["text"] and "from -1 to 1" in f["text"]
    st = {"mean": [0.0], "std": [0.5], "q01": [0.3], "q99": [0.3]}  # no min or max stored
    stats = {"observation.state": st, "action": {"mean": [0.0], "std": [0.5]}}
    one = {k: {"arm": {"start": 0, "end": 1}} for k in ("state", "action")}
    (f,) = audit_groot(stats, one)
    assert f["issue"] == "flat_quantiles" and "goes from" not in f["text"]


def test_names_nested_one_level_still_name_every_value():
    # Unitree's converter writes names as [["kLeftShoulderPitch", ...]]
    info = {"features": {"action": {"dtype": "float32", "shape": [3], "names": [["a", "b", "c"]]}}}
    stats = {"action": {"mean": [0.0] * 3, "std": [0.5, 0.5, 0.0], "min": [-1.0] * 3,
                        "max": [1.0] * 3}}  # fmt: skip
    (f,) = audit(info, stats)
    assert (f["issue"], f["name"]) == ("near_zero_std", "c")
    info["features"]["action"]["names"] = [["a", "b"]]
    assert "bad_names" in {f["issue"] for f in audit(info, stats)}


def test_names_are_checked_only_where_lerobot_uses_them():
    # OpenPI's example converter calls its columns state and actions, one name for the vector
    info = {"features": {k: {"dtype": "float32", "shape": [7], "names": [k]}
                         for k in ("state", "actions")}}  # fmt: skip
    st = {"mean": [0.0] * 7, "std": [0.5] * 7, "min": [-1.0] * 7, "max": [1.0] * 7}
    assert audit(info, {"state": st, "actions": st}) == []


def test_a_groot_percentile_range_next_to_nothing_is_still_flagged():
    (f,) = _groot(state_q01=[-0.9, -0.9, 0.3], state_q99=[0.9, 0.9, 0.30005])
    assert f["issue"] == "flat_quantiles" and "clip" in f["text"] and "constant" not in f["text"]
