"""Run a policy through a stress suite with lerobot's own rollout loop; one stored row per episode.

Needs the `sim` extra (torch, lerobot, simulators). Reuses lerobot's public factories and
`rollout()` rather than forking the eval loop, so whatever lerobot-eval does to observations and
actions, relia does too.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from relia.core import setup, store
from relia.core.taxonomy import STAGES, classify
from relia.sim import perturb

log = logging.getLogger("relia")


@dataclass
class Loaded:
    path: str
    env_type: str
    task: str
    env_cfg: object
    policy: object
    pre: object
    post: object
    env_pre: object
    env_post: object
    instruction: str | None = None  # language prompt for VLAs; None keeps the env's own


def load(policy_path: str, env_type: str, task: str, device: str = "auto") -> Loaded:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import configs as env_configs
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies import make_policy, make_pre_post_processors

    from relia.robot.migrate import ensure_current

    name, policy_path = policy_path, ensure_current(policy_path)
    from relia.sim.fastsim import speed_up

    speed_up(env_type)
    from relia.core.axes import ENVS

    env_cls = getattr(env_configs, ENVS[env_type].config)
    env_cfg = env_cls(task=task)
    pcfg = PreTrainedConfig.from_pretrained(policy_path)
    pcfg.pretrained_path = policy_path
    from relia.core.setup import pick_device

    pcfg.device = pick_device(device)
    policy = make_policy(cfg=pcfg, env_cfg=env_cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=pcfg,
        pretrained_path=policy_path,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)}},
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=pcfg)
    return Loaded(name, env_type, task, env_cfg, policy, pre, post, env_pre, env_post)


def longest_run(flags) -> int:
    """Longest run of consecutive True values."""
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def _frames_cb(store_frames: list, every: int, max_width: int = 320):
    """Keep every `every`-th rendered frame, downscaled by whole steps to at most ~max_width."""
    state = {"i": 0}

    def cb(env):
        if state["i"] % every == 0:
            frames = env.call("render")
            step = -(-frames[0].shape[1] // max_width)  # ceiling: 96 px -> 1, 640 px -> 2
            store_frames.append([np.ascontiguousarray(f[::step, ::step]) for f in frames])
        state["i"] += 1

    return cb


def run_cell(
    m: Loaded,
    axis: str,
    severity: float,
    seeds: list[int],
    out_dir: Path,
    run_name: str,
    batch: int = 10,
    clips: str = "failures",  # "failures" | "none" | "all"
) -> list[store.Episode]:
    """All episodes of one (axis, severity) cell, in batches of `batch` envs."""
    import torch
    from lerobot.envs.factory import make_env
    from lerobot.scripts.lerobot_eval import rollout
    from lerobot.utils.io_utils import write_video
    from lerobot.utils.random_utils import set_seed

    fps = perturb.ENVS[m.env_type].fps
    made_by = setup.collect(str(m.policy.config.device), batch, m.instruction)
    every = 2
    episodes: list[store.Episode] = []
    for start in range(0, len(seeds), batch):
        chunk = seeds[start : start + batch]
        envs = make_env(m.env_cfg, n_envs=len(chunk), use_async_envs=False)
        venv = next(iter(next(iter(envs.values())).values()))
        perturb.wrap_vector_env(venv, axis, severity, m.env_type)
        perturb.set_instruction(venv, m.instruction)
        perturb.watch_contact(venv, STAGES.get(m.task, {}).get("contact_geom"))
        perturb.check_instruction(venv, m.instruction)
        frames: list = []
        cb = _frames_cb(frames, every) if clips != "none" else None
        set_seed(chunk[0])  # policy-side randomness (e.g. diffusion noise) follows the seeds too
        t0 = time.time()
        with torch.no_grad():
            out = rollout(
                env=venv,
                policy=m.policy,
                env_preprocessor=m.env_pre,
                env_postprocessor=m.env_post,
                preprocessor=m.pre,
                postprocessor=m.post,
                seeds=chunk,
                render_callback=cb,
            )
        wall = (time.time() - t0) / len(chunk)
        params = perturb.episode_params(venv)
        traces = perturb.contact_traces(venv)
        venv.close()
        rewards = out["reward"].cpu().numpy()
        success = out["success"].cpu().numpy()
        done = out["done"].cpu().numpy()
        for i, seed in enumerate(chunk):
            ends = np.flatnonzero(done[i])
            n = int(ends[0]) + 1 if len(ends) else rewards.shape[1]
            r = [round(float(x), 4) for x in rewards[i, :n]]
            ok = bool(success[i, :n].any())
            trace = traces[i] if i < len(traces) else None
            hold = longest_run(trace[0][:n]) if trace is not None else None
            moved = round(max(trace[1][:n], default=0.0) * 1000, 1) if trace is not None else None
            ep = store.Episode(
                run=run_name, policy=m.path, env=m.env_type, task=m.task, seed=int(seed),
                axis=axis, severity=float(severity), success=ok, steps=n, rewards=r,
                label=classify(m.task, r, ok, hold, moved),
                params=params[i] if i < len(params) else {},
                wall_s=round(wall, 3), contact_hold=hold, moved_mm=moved, setup=made_by,
            )  # fmt: skip
            want = clips == "all" or (clips == "failures" and not ok)
            if want and frames:
                clip = f"clips/{axis}_{severity:g}_{seed}.mp4"
                upto = n // every + 1
                write_video(
                    str(out_dir / clip),
                    np.stack([f[i] for f in frames[:upto]]),
                    max(1, fps // every),
                )
                ep.clip = clip
            episodes.append(ep)
        ok_n = sum(e.success for e in episodes[-len(chunk) :])
        log.info(
            "%s %s=%g seeds %d-%d: %d/%d ok", run_name, axis, severity, chunk[0], chunk[-1], ok_n,
            len(chunk),
        )  # fmt: skip
    return episodes
