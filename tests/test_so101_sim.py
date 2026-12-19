"""Simulated SO-101 (needs mujoco and a one-time download): RELIA_SIM_TESTS=1 pytest -k so101"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RELIA_SIM_TESTS") != "1", reason="set RELIA_SIM_TESTS=1 to run simulator tests"
)


@pytest.fixture
def blank_cameras(monkeypatch):
    """Black frames instead of rendered ones, for tests that check only actions or the box: the
    scripted teacher never looks at images, and rendering is ~95% of their time (most on CI's
    software renderer)."""
    import numpy as np

    from relia.sim.so101_sim import SO101Sim

    monkeypatch.setattr(
        SO101Sim, "_render", lambda self, camera: np.zeros((*self.size, 3), np.uint8)
    )


@pytest.fixture(scope="module")
def sim():
    from relia.sim.so101_sim import SO101Sim

    s = SO101Sim(size=(120, 160))
    yield s
    s.disconnect()


def test_so101_sim_speaks_the_real_followers_names_and_units(sim):
    from relia.checks.robot_check import SO101_JOINTS
    from relia.sim.so101_sim import JOINTS

    assert JOINTS == SO101_JOINTS
    assert list(sim.action_features) == JOINTS
    sim.start_episode()
    obs = sim.get_observation()
    assert obs["front"].shape == obs["wrist"].shape == (120, 160, 3)
    target = {j: 0.0 for j in JOINTS} | {"shoulder_pan.pos": 20.0, "gripper.pos": 60.0}
    for _ in range(60):
        sim.send_action(target)
    now = sim.from_qpos(sim.data.qpos[:6])
    assert now["shoulder_pan.pos"] == pytest.approx(20.0, abs=2.0)  # degrees in, degrees out
    assert now["gripper.pos"] == pytest.approx(60.0, abs=5.0)  # 0..100 in, 0..100 out


def test_so101_sim_puts_the_box_where_the_sheet_says(sim):
    sim.start_episode(placement={"x_mm": 50.0, "y_mm": 150.0, "yaw_deg": 90.0})
    x, y, z = sim.data.qpos[sim._box_q : sim._box_q + 3]
    assert x == pytest.approx(0.12 + 0.150, abs=1e-3) and y == pytest.approx(
        -0.10 + 0.050, abs=1e-3
    )
    assert z == pytest.approx(0.03, abs=2e-3) and sim.box_lift() == pytest.approx(0.0, abs=1e-6)


def test_so101_sim_succeeds_only_when_the_box_is_lifted(sim):
    from relia.sim.so101_sim import JOINTS

    sim.start_episode()
    hold = {j: 0.0 for j in JOINTS}
    sim.send_action(hold)
    assert not sim.latest.is_success[0]
    sim.data.qpos[sim._box_q + 2] += 0.08  # as if grasped and lifted
    sim.data.qvel[:] = 0
    sim.send_action(hold)
    assert sim.latest.is_success[0] and sim.episode_ended


def test_so101_sim_times_out_as_a_failure():
    from relia.sim.so101_sim import JOINTS, SO101Sim

    s = SO101Sim(fps=10, max_s=1.0, size=(60, 80))
    s.start_episode()
    for _ in range(10):
        s.send_action({j: 0.0 for j in JOINTS})
    assert s.episode_ended and not s.latest.is_success[0] and s.latest.truncated[0]


def test_so101_scripted_pick_lifts_the_box_from_most_placements():
    from relia.races.real import Workspace, schedule
    from relia.sim.so101_demo import run_scripted
    from relia.sim.so101_sim import SO101Sim

    s = SO101Sim(size=(60, 80), max_s=10)
    ok = [run_scripted(s, p.placement) for p in schedule(1, 40, Workspace())]
    assert sum(ok) >= 39  # measured 100 of 100 on seeds 0, 1, 1000 and 2000


def test_so101_scripted_pick_reaches_boxes_near_the_base():
    """Near the base the old teacher folded the wrist camera into the shoulder or swung the
    jaws into the box on a joint-space descent, and closed 4-7 cm above it: 15 of 100 placements
    on seed 1000 failed, and policies trained on its demos stayed below that ceiling."""
    from relia.sim.so101_demo import run_scripted
    from relia.sim.so101_sim import SO101Sim

    s = SO101Sim(size=(60, 80), max_s=10)
    near = [(60, 10, 15), (40, 0, 0), (60, 50, 75), (100, 40, 0), (120, 20, 90), (0, 140, 75)]
    ok = [run_scripted(s, {"x_mm": x, "y_mm": y, "yaw_deg": w}) for x, y, w in near]
    assert all(ok), ok


def test_so101_scripted_pick_grips_with_little_wrist_roll():
    """Nearly the same box pose must map to nearly the same grasp: wrist angles ~300 degrees apart
    for the same grip made a trained ACT average them and close above the box."""
    from relia.races.real import Workspace, schedule
    from relia.sim.so101_demo import scripted_pick
    from relia.sim.so101_sim import SO101Sim

    s = SO101Sim(size=(60, 80), max_s=10)
    rolls = []
    for p in schedule(1, 30, Workspace()):  # actions only: no camera renders needed
        s.start_episode(placement=p.placement)
        for act in scripted_pick(s):
            if act["gripper.pos"] == 0.0:
                rolls.append(act["wrist_roll.pos"])
                break
            s.send_action(act)
    assert sum(abs(r) <= 60 for r in rolls) >= 27, sorted(rolls)


def test_so101_demos_are_a_lerobot_dataset_with_the_followers_features(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from relia.sim.so101_demo import record_dataset

    kept, tried, other = record_dataset(tmp_path / "ds", 3, seed=1, size=(60, 80))
    assert kept == 3 and tried >= 3 and other == 0
    ds = LeRobotDataset("local/so101_sim_pick", root=tmp_path / "ds")
    assert ds.meta.total_episodes == 3
    assert ds.meta.features["action"]["names"][0] == "shoulder_pan.pos"
    assert {"observation.images.front", "observation.images.wrist"} <= set(ds.meta.features)
    # and the demos pass relia's own demo check: they end settled, not mid-lift
    from relia.cli import main

    assert main(["check-demos", str(tmp_path / "ds"), "--repo-id", "local/so101_sim_pick"]) == 0


def test_replay_scripted_sends_the_simulators_plan_to_the_arm_after_a_slow_ramp(tmp_path):
    from relia.races.real import AutoOperator, TerminalOperator, Workspace, schedule
    from relia.sim.scripted import HOLD, Replay, plan, replay
    from relia.sim.so101_demo import plan_steps
    from relia.sim.so101_sim import JOINTS, SO101Sim

    class Arm:  # a follower that remembers what it was sent
        def __init__(self):
            self.sent = []

        def get_observation(self):
            return dict.fromkeys(JOINTS, 10.0)

        def send_action(self, a):
            self.sent.append(dict(a))

    sim, arm = SO101Sim(size=(60, 80), max_s=10), Arm()
    pairs = schedule(2000, 3, Workspace())
    marks = iter(["y", "n", "y"])
    op = TerminalOperator(
        "me", "pick", 3, ask=lambda q: next(marks) if q.startswith("Did") else "", say=print
    )
    rows = replay(Replay(sim, arm, fps=30, ramp_s=1.0, sleep=lambda _: None), op, "pick", pairs,
                  tmp_path)  # fmt: skip
    assert [r.success for r in rows] == [True, False, True]  # the person's marks, not the sim's
    assert all(r.env == "real" for r in rows)
    actions, _ = plan(sim, pairs[2].placement)
    assert len(actions) == plan_steps() + HOLD
    last = arm.sent[-len(actions) :]
    assert last == actions  # exactly the simulator's plan
    ramp = arm.sent[-len(actions) - 29 : -len(actions)]  # 1 s at 30 fps, then the plan
    assert len(arm.sent) == 3 * (29 + len(actions))
    elbow = [a["elbow_flex.pos"] for a in (ramp[0], ramp[-1], actions[0])]
    assert abs(elbow[0] - 10.0) < abs(elbow[2] - 10.0) / 10  # starts where the arm is
    assert elbow[1] == pytest.approx(elbow[2], abs=1.0)  # and ends at the plan's first pose
    # rerunning the same command continues where it stopped; the sim run marks itself
    again = replay(Replay(sim), AutoOperator("sim"), "pick", schedule(2000, 4, Workspace()),
                   tmp_path)  # fmt: skip
    assert len(again) == 4 and again[3].env == "sim"


def test_demos_record_the_whole_lift_not_just_up_to_the_success_line(blank_cameras):
    """Demos cut off when the box crossed 5 cm taught ACT to lift to about 5 cm and stop: 8 of
    its 22 failures held the box at 37-49 mm until time ran out."""
    from relia.races.real import Workspace, schedule
    from relia.sim.so101_demo import HOLD, plan_steps, run_scripted
    from relia.sim.so101_sim import SO101Sim

    s = SO101Sim(size=(60, 80), max_s=10)
    seen = []
    for p in schedule(1, 6, Workspace()):
        frames = []
        ok = run_scripted(s, p.placement, lambda o, a, f=frames: f.append(s.box_lift()), full=True)
        if ok:
            seen.append((len(frames), max(frames)))
    assert len(seen) >= 4
    assert all(n == plan_steps() + HOLD for n, _ in seen)
    assert all(top > 0.08 for _, top in seen)  # well past the 0.05 m line
    assert s.lift_m == 0.05  # the line is put back


def test_so101_sim_records_stages_contact_and_movement_without_changing_the_outcome():
    from relia.races.real import Workspace, schedule
    from relia.sim.so101_demo import run_scripted
    from relia.sim.so101_sim import JOINTS, SO101Sim

    s = SO101Sim(size=(60, 80), max_s=10)
    place = schedule(1, 1, Workspace())[0].placement
    assert run_scripted(s, place)
    rewards, hold, moved = s.trace()
    assert rewards[-1] == 3 and max(rewards[:-1]) < 3  # success ends the episode at stage 3
    assert hold >= 1 and moved >= 0
    s.start_episode(placement=place)
    for _ in range(5):
        s.send_action({j: 0.0 for j in JOINTS})
    assert s.trace() == ([0, 0, 0, 0, 0], 0, 0.0)


def test_a_box_tipped_onto_a_corner_is_not_counted_as_lifted():
    # Found in finding 14's clips: a "dropped" label on a box tipped against the gripper. Balanced
    # on a corner, a 4 x 4 x 6 cm box's centre rises about 1.1 cm, past the old 1 cm lift line.
    import numpy as np

    from relia.sim.so101_sim import SO101Sim

    s = SO101Sim(size=(60, 80))
    s.start_episode()
    a = s._box_q
    s.data.qpos[a + 2] = s._z0 + 0.011  # centre height of the box balanced on a corner
    s.data.qpos[a + 3 : a + 7] = [0.88, 0.28, 0.37, 0.0]  # tipped (unit quaternion, roughly)
    s.data.qpos[a + 3 : a + 7] /= np.linalg.norm(s.data.qpos[a + 3 : a + 7])
    s._mj.mj_forward(s.model, s.data)
    s._record(False)
    assert s.trace()[0][-1] < 2
    s.data.qpos[a + 2] = s._z0 + 0.025  # held off the floor
    s._mj.mj_forward(s.model, s.data)
    s._record(False)
    assert s.trace()[0][-1] == 2


def test_the_lift_line_is_above_any_tip_of_the_box():
    import math

    from relia.sim.so101_sim import LIFT_STAGE_M, SO101Sim

    s = SO101Sim(size=(60, 80))
    hx, hy, hz = s.model.geom("box").size  # half sizes
    corner_rise = math.sqrt(hx**2 + hy**2 + hz**2) - hz  # centre height balanced on a corner
    assert corner_rise < LIFT_STAGE_M


def _grip_roll(s, placement, other=False):
    from relia.sim.so101_demo import scripted_pick

    s.start_episode(placement=placement)
    for act in scripted_pick(s, other=other):
        if act["gripper.pos"] == 0.0:
            return act["wrist_roll.pos"]
        s.send_action(act)


def test_so101_scripted_pick_can_take_the_adjacent_face():
    """--other-grip: the same box gripped across the next face, 90 degrees of wrist roll away,
    a grip that is just as valid on a square box; demos that mix the two are what check-demos
    must judge (finding 15)."""
    from relia.races.real import Workspace, schedule
    from relia.sim.so101_demo import run_scripted
    from relia.sim.so101_sim import SO101Sim

    s = SO101Sim(size=(60, 80), max_s=10)
    gaps, ok = [], []
    for p in schedule(1, 20, Workspace()):
        a, b = _grip_roll(s, p.placement), _grip_roll(s, p.placement, other=True)
        gaps.append(abs(a - b))
        ok.append(run_scripted(s, p.placement, other=True))
    assert sum(85 <= g <= 115 for g in gaps) >= 16, sorted(gaps)  # 18 of 20 on seed 1
    assert sum(ok) >= 19  # the other grip still lifts the box (20 of 20 on seed 1)


def test_so101_demos_with_no_other_grip_are_unchanged(tmp_path, blank_cameras):
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from relia.sim.so101_demo import record_dataset

    record_dataset(tmp_path / "a", 3, seed=1, size=(60, 80))
    record_dataset(tmp_path / "b", 3, seed=1, size=(60, 80), other_grip=0.0)
    kept, _, other = record_dataset(tmp_path / "c", 3, seed=1, size=(60, 80), other_grip=1.0)
    assert other == kept  # every kept demo took the other grip
    import json

    grips = json.loads((tmp_path / "c" / "relia_grips.json").read_text())
    assert grips == {"other_grip": 1.0, "other_episodes": [0, 1, 2]}  # which ones, for scoring
    assert not (tmp_path / "a").joinpath("relia_grips.json").exists()  # default sets unchanged
    acts = [
        np.asarray(LeRobotDataset("local/so101_sim_pick", root=tmp_path / x).hf_dataset["action"])
        for x in "abc"
    ]
    assert np.array_equal(acts[0], acts[1])
    assert kept == 3 and not np.array_equal(acts[0][:, 4], acts[2][: len(acts[0]), 4])


def test_verify_reruns_scripted_rows_with_the_scripted_plan(tmp_path, capsys, blank_cameras):
    """replay-scripted rows name no checkpoint; verify reruns the plan instead of downloading."""
    from relia.cli import main

    out = tmp_path / "scripted_check"
    assert main(["replay-scripted", "--robot", "so101-sim", "--out", str(out), "--max", "3"]) == 0
    capsys.readouterr()
    assert main(["verify", str(out / "scripted" / "episodes.jsonl"), "--batches", "3"]) == 0
    printed = capsys.readouterr().out
    assert "Reproduced: 3 of 3" in printed
    assert "sim_size" not in printed  # the plan never renders, so no camera size is assumed
