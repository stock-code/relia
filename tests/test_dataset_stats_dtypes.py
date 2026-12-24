"""Integer and bool policy features (lerobot #5852): the normalizer casts the stats to the
feature's dtype, so fractional stats are cut to whole numbers and bool features crash."""

import copy

import pytest
from test_dataset_stats_traps import _write_meta
from test_demos_stats import _meta

from relia.checks import dataset_stats
from relia.cli import main

# the published stats of two public Hub datasets' columns
VEHICLE_STATUS = {"mean": [0.7726889960211364], "std": [0.41924578063378826]}
LIFT_HOMED = {"mean": [0.95140211824813], "std": [0.2150258766779042]}


def _with(key, dtype, st=None, shape=(1,)):
    info, stats = copy.deepcopy(_meta())
    info["features"][key] = {"dtype": dtype, "shape": list(shape), "names": None}
    if st is not None:
        stats[key] = st
    return info, stats


def _dtype_findings(info, stats):
    return [f for f in dataset_stats.audit(info, stats) if f["issue"] == "non_float_policy_feature"]


@pytest.mark.parametrize("dtype", ["int64", "int32", "uint8"])
def test_integer_observation_with_a_fractional_std_is_flagged(dtype):
    [f] = _dtype_findings(*_with("observation.vehicle_status", dtype, VEHICLE_STATUS))
    assert f["feature"] == "observation.vehicle_status" and f["value"] == dtype
    for part in (dtype, "std 0.419", "1e8", "MEAN_STD", "lerobot #5852", "float32"):
        assert part in f["text"]
    assert "state_dict" not in f["text"]  # the next float feature puts the stats back


def test_integer_observation_with_a_std_above_1_is_not_said_to_reach_1e8():
    st = {"mean": [2.5], "std": [2.7]}
    [f] = _dtype_findings(*_with("observation.gear", "int64", st))
    assert "1e8" not in f["text"] and "whole numbers" in f["text"] and "#5852" in f["text"]


def test_integer_observation_whose_stats_survive_the_cast_is_clean():
    st = {"mean": [3.0], "std": [2.0]}
    assert _dtype_findings(*_with("observation.gear", "int64", st)) == []


def test_bool_observation_is_flagged_as_a_crash():
    [f] = _dtype_findings(*_with("observation.lift_homed", "bool", LIFT_HOMED))
    assert "NotImplementedError" in f["text"] and "#5852" in f["text"] and "1e8" not in f["text"]


@pytest.mark.parametrize("whole", [False, True])
def test_integer_action_also_cuts_the_other_features_saved_stats(whole):
    info, stats = copy.deepcopy(_meta())
    info["features"]["action"]["dtype"] = "int64"
    n = len(stats["action"]["std"])
    stats["action"] |= {"mean": [1.0 if whole else 1.5] * n, "std": [2.0 if whole else 0.5] * n}
    [f] = _dtype_findings(info, stats)
    assert "state_dict()" in f["text"] and "#5852" in f["text"]
    assert ("1e8" in f["text"]) is not whole


def test_bool_action_is_flagged():
    info, stats = copy.deepcopy(_meta())
    info["features"]["action"]["dtype"] = "bool"
    [f] = _dtype_findings(info, stats)
    assert "NotImplementedError" in f["text"]


@pytest.mark.parametrize(
    ("key", "dtype"),
    [
        ("next.done", "bool"),
        ("next.success", "bool"),
        ("episode_index", "int64"),
        ("task_index", "int64"),
        ("frame_index", "int64"),
        ("index", "int64"),
        ("source_frame_index", "int64"),
        ("annotation.state_valid", "bool"),
        # lerobot hands the normalizer the exact "action" key only
        ("action.gripper_open", "bool"),
        ("action_is_pad", "bool"),
        # no lerobot policy but gaussian_actor normalizes ENV features
        ("observation.environment_state", "int64"),
        ("observation.language", "string"),
        ("observation.effort", "float64"),
    ],
)
def test_columns_lerobot_does_not_normalize_as_integers_are_clean(key, dtype):
    assert _dtype_findings(*_with(key, dtype, VEHICLE_STATUS)) == []


@pytest.mark.parametrize("dtype", ["int64", "bool"])
def test_a_feature_without_stats_passes_through_untouched_so_it_is_not_flagged(dtype):
    assert _dtype_findings(*_with("observation.flag", dtype)) == []


@pytest.mark.parametrize("dtype", ["image", "video"])
def test_cameras_are_not_flagged(dtype):
    st = {"mean": [[[0.4]]] * 3, "std": [[[0.2]]] * 3}
    assert _dtype_findings(*_with("observation.images.top", dtype, st, (480, 640, 3))) == []


def test_broken_stats_do_not_crash_the_check():
    st = {"mean": [None], "std": [float("nan")]}
    assert _dtype_findings(*_with("observation.flag", "int64", st)) == []
    assert _dtype_findings(*_with("observation.flag", "int64", {"mean": [float("inf")]})) == []


@pytest.mark.parametrize(
    ("key", "dtype", "st"),
    [
        ("observation.vehicle_status", "int64", VEHICLE_STATUS),
        ("observation.lift_homed", "bool", LIFT_HOMED),
        ("observation.vehicle_status", "float32", VEHICLE_STATUS),
    ],
)
def test_command_exit_code(tmp_path, capsys, key, dtype, st):
    _write_meta(tmp_path, *_with(key, dtype, st))
    rc = main(["check-demos", str(tmp_path), "--stats-only"])
    out = capsys.readouterr().out
    assert (rc == 1) is (dtype != "float32") and "#5852" in out


def test_the_claims_hold_on_the_installed_lerobot():
    """Where lerobot is installed: the finding describes what its normalizer really does. When
    this fails after an upgrade, #5852 is fixed there and the check needs a version note."""
    torch = pytest.importorskip("torch")
    norm = pytest.importorskip("lerobot.processor.normalize_processor")
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature

    key, arm = "observation.flag", "observation.state"

    def step(mode="MEAN_STD"):
        kinds = {key: FeatureType.STATE, arm: FeatureType.STATE, "action": FeatureType.ACTION}
        return norm.NormalizerProcessorStep(
            features={k: PolicyFeature(type=t, shape=(1,)) for k, t in kinds.items()},
            norm_map=dict.fromkeys(kinds.values(), NormalizationMode[mode]),
            stats={k: {"mean": [0.75], "std": [0.5], "min": [0.0], "max": [1.0]} for k in kinds},
        )

    one = torch.ones(1, 1, dtype=torch.int64)
    out = step()._normalize_observation({key: one}, inverse=False)[key]
    assert out.item() == pytest.approx(1e8)
    for mode in ("MEAN_STD", "MIN_MAX"):
        with pytest.raises(NotImplementedError):
            step(mode)._normalize_observation({key: one.bool()}, inverse=False)
        s = step(mode)
        s._normalize_action(one, inverse=False)
        assert s.state_dict()[f"{arm}.std"].item() == 0
