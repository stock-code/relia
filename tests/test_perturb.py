from typing import ClassVar

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from relia.sim.perturb import AXES, Contact, Perturb  # noqa: E402


class Toy(gym.Env):
    """Tiny env: observation is a grey image plus a vector; it records the actions it executes."""

    def __init__(self):
        self.observation_space = gym.spaces.Dict({})
        self.action_space = gym.spaces.Box(-10, 10, shape=(2,))
        self.executed = []

    def _obs(self):
        return {"pixels": {"top": np.full((20, 40, 3), 200, np.uint8)}, "agent_pos": np.zeros(2)}

    def reset(self, *, seed=None, options=None):
        self.executed = []
        return self._obs(), {}

    def step(self, action):
        self.executed.append(np.array(action))
        return self._obs(), 0.0, False, False, {}


def run(axis, severity, steps=4, seed=3):
    env = Perturb(Toy(), axis, severity, "aloha")
    obs, _ = env.reset(seed=seed)
    frames = [obs["pixels"]["top"]]
    for t in range(steps):
        obs, *_ = env.step(np.array([t, t], float))
        frames.append(obs["pixels"]["top"])
    return env, frames


@pytest.mark.parametrize("axis", [*AXES, "baseline"])
def test_severity_zero_is_an_exact_no_op(axis):
    env, frames = run(axis, 0.0)
    assert all((f == 200).all() for f in frames)
    assert [a.tolist() for a in env.unwrapped.executed] == [[t, t] for t in range(4)]


def test_brightness_darkens_and_vector_obs_untouched():
    env = Perturb(Toy(), "brightness", 1.0, "aloha")
    obs, _ = env.reset(seed=1)
    assert obs["pixels"]["top"].max() == 80 and (obs["agent_pos"] == 0).all()


def test_occlusion_patch_is_grey_and_seeded():
    _, f1 = run("occlusion", 1.0, seed=5)
    _, f2 = run("occlusion", 1.0, seed=5)
    _, f3 = run("occlusion", 1.0, seed=6)
    assert (
        (f1[0] == 127).any() and np.array_equal(f1[0], f2[0]) and not np.array_equal(f1[0], f3[0])
    )


def test_latency_delays_commands_by_k_steps():
    env, _ = run("latency", 1.0, steps=8)  # aloha 50 Hz: 100 ms = 5 steps
    executed = [a[0] for a in env.unwrapped.executed]
    assert env.params["steps"] == 5
    assert executed == [0, 0, 0, 0, 0, 0, 1, 2]


def test_action_noise_is_seeded_per_episode():
    e1, _ = run("action_noise", 1.0, seed=9)
    e2, _ = run("action_noise", 1.0, seed=9)
    a1 = np.array(e1.unwrapped.executed)
    assert np.array_equal(a1, np.array(e2.unwrapped.executed))
    assert not np.allclose(a1, [[t, t] for t in range(4)])


def test_unknown_axis_is_rejected():
    with pytest.raises(ValueError):
        Perturb(Toy(), "gravity", 1.0, "aloha")


class FakeLocalVectorEnv:
    """lerobot 0.7's LocalVectorEnv shape: some sub-envs built, the rest built later from fns."""

    def __init__(self):
        self._env_fns = [Toy, Toy]
        self._envs = [Toy()]


def test_instruction_reaches_built_and_lazily_built_envs():
    # The ALOHA env reports its gym id ("AlohaTransferCube-v0") as the language instruction;
    # a VLA trained on a sentence then gets a meaningless prompt (SmolVLA: 0/10, never touched).
    from relia.sim.perturb import set_instruction, wrap_vector_env

    v = FakeLocalVectorEnv()
    wrap_vector_env(v, "brightness", 0.5, "aloha")
    set_instruction(v, "Pick up the cube with the right arm and transfer it to the left arm.")
    later = v._env_fns[1]()
    for env in (v._envs[0], later):
        assert env.task_description.startswith("Pick up the cube")
        assert env.task.startswith("Pick up the cube")
    assert isinstance(v._envs[0].env, Perturb)  # stress wrapper kept underneath
    set_instruction(v, None)  # no instruction: nothing changes


def test_stress_params_still_recorded_under_an_instruction():
    from relia.sim.perturb import episode_params, set_instruction, wrap_vector_env

    v = FakeLocalVectorEnv()
    wrap_vector_env(v, "noise", 1.0, "aloha")
    set_instruction(v, "do the task")
    v._envs[0].reset(seed=1)
    assert episode_params(v) == [{"sigma": 40.0}]


def test_unknown_env_fails_fast():
    with pytest.raises(ValueError, match="unknown env"):
        Perturb(Toy(), "latency", 1.0, "mujoco_kitchen")


def test_object_shift_offset_is_seeded_and_bounded():
    from relia.sim.perturb import shift_offset

    a, b = shift_offset(1000, 1.0), shift_offset(1000, 1.0)
    assert (a == b).all()  # same seed, same offset for every policy
    assert not (a == shift_offset(1001, 1.0)).all()
    for seed in range(200):
        r = float(np.hypot(*shift_offset(seed, 0.5)))
        assert 0.0125 - 1e-9 <= r <= 0.025 + 1e-9  # 5 cm * severity, at least half of it


def test_contact_trace_is_recorded_per_step_and_survives_other_wrappers():
    """The reward only sees one finger; relia records contact with any robot part itself."""
    from relia.sim.perturb import contact_traces, set_instruction, watch_contact, wrap_vector_env

    pattern = iter([False, True, True, False])
    v = FakeLocalVectorEnv()
    wrap_vector_env(v, "noise", 1.0, "aloha")
    set_instruction(v, "do the task")
    spots = iter([(0.0, 0.0), (0.0, 0.0), (0.003, 0.004), (0.003, 0.004), (0.0, 0.01)])
    watch_contact(
        v,
        "red_box",
        touching=lambda env, obj: next(pattern),
        where=lambda env, obj: np.array(next(spots)),
    )
    env = v._envs[0]
    env.reset(seed=1)  # start position read here
    for _ in range(4):
        env.step(np.zeros(2))
    ((trace, moved),) = contact_traces(v)
    assert trace == [False, True, True, False]
    assert moved == pytest.approx([0.0, 0.005, 0.005, 0.01])
    spots = iter([(1.0, 1.0)])
    env.reset(seed=2)
    assert contact_traces(v) == [([], [])]  # a new episode starts new traces


class Described(Toy):
    task_description = "AlohaTransferCube-v0"
    task = "AlohaTransferCube-v0"


def test_contact_and_stress_wrappers_keep_the_instruction_visible():
    # Found overnight 2026-11-16: the contact wrapper (outermost) hid the instruction from
    # lerobot, which then sent SmolVLA an empty prompt; it never touched the cube in 50 of 50
    # episodes, and rows stopped reproducing. Without the wrapper all 20 checked seeds matched.
    from relia.sim.perturb import set_instruction, watch_contact, wrap_vector_env

    v = FakeLocalVectorEnv()
    v._env_fns, v._envs = [Described, Described], [Described()]
    wrap_vector_env(v, "noise", 1.0, "aloha")
    set_instruction(v, "Pick up the cube")
    watch_contact(v, "red_box", touching=lambda e, o: False, where=lambda e, o: np.zeros(2))
    for env in (v._envs[0], v._env_fns[1]()):
        assert env.task_description == env.task == "Pick up the cube"
    # without an instruction, the env's own one shows through the stress and contact wrappers
    plain = Contact(Perturb(Described(), "noise", 1.0, "aloha"), "red_box")
    assert plain.task_description == "AlohaTransferCube-v0"


def test_a_run_refuses_to_start_when_the_policy_would_not_see_its_instruction():
    # Guard: any future wrapper that hides the instruction fails loudly at the start of a run
    # instead of quietly sending a VLA an empty prompt.
    from relia.sim.perturb import check_instruction, set_instruction

    v = FakeLocalVectorEnv()
    v._env_fns, v._envs = [Described, Described], [Described()]
    set_instruction(v, "Pick up the cube")
    check_instruction(v, "Pick up the cube")  # visible: fine
    check_instruction(v, None)  # no instruction asked for: nothing to check
    v._envs = [gym.Wrapper(e) for e in v._envs]  # a wrapper that doesn't relay it
    with pytest.raises(RuntimeError, match="would not see the instruction"):
        check_instruction(v, "Pick up the cube")


class _Con:
    def __init__(self, g1, g2):
        self.geom1, self.geom2 = g1, g2


class _Model:
    geoms: ClassVar = ["table", "red_peg", "socket-1", "socket-2", "palm_r", "palm_l"]
    bodies: ClassVar = {
        "table": "world",
        "red_peg": "peg",
        "socket-1": "socket",
        "socket-2": "socket",
        "palm_r": "vx300s_right/gripper",
        "palm_l": "vx300s_left/gripper",
    }

    def name2id(self, name, kind):
        return self.geoms.index(name)

    def id2name(self, i, kind):
        return self.bodies[self.geoms[i]] if kind == "body" else self.geoms[i]

    @property
    def geom_bodyid(self):
        return list(range(len(self.geoms)))


class _PhysEnv:
    def __init__(self, pairs):
        m = _Model()
        ids = [(m.geoms.index(a), m.geoms.index(b)) for a, b in pairs]

        data = type("Data", (), {"ncon": len(ids), "contact": [_Con(a, b) for a, b in ids]})

        class Phys:
            model = m

        Phys.data = data()

        class Inner:
            physics = Phys()

        class Unwrapped:
            _env = Inner()

        self.unwrapped = Unwrapped()


def test_robot_touching_needs_every_part_of_a_two_part_task():
    # Insertion needs the robot on the peg AND on the socket (any of its four walls); the reward
    # only checks one finger on each, so a palm on the socket read as "never grasped both parts".
    from relia.sim.perturb import robot_touching

    both = (("red_peg",), ("socket-1", "socket-2"))
    env = _PhysEnv([("red_peg", "palm_r"), ("palm_l", "socket-2")])
    assert robot_touching(env, both)
    assert not robot_touching(_PhysEnv([("red_peg", "palm_r")]), both)  # peg only
    assert not robot_touching(_PhysEnv([("red_peg", "table"), ("socket-1", "table")]), both)
    assert robot_touching(_PhysEnv([("red_peg", "palm_r")]), "red_peg")  # one object, as before
