"""First-run checks: known traps, and what a full run will cost on this machine.

`relia check` loads the policy, runs two episodes and prints these; this module holds the parts
that don't need torch or a simulator."""

from __future__ import annotations

from dataclasses import dataclass

# lerobot policy types that read a language instruction (lerobot 0.7)
LANGUAGE_POLICIES = {"smolvla", "pi0", "pi05", "xvla", "groot"}


def advice(policy_type: str, instruction: str | None, env_type: str) -> list[str]:
    out = []
    if policy_type in LANGUAGE_POLICIES and not instruction:
        out.append(
            f"{policy_type} reads a language instruction, but none was given: lerobot's "
            f"{env_type} env sends its gym id instead (SmolVLA scored 0% that way). Pass "
            "--instruction with the sentence from the policy's training data."
        )
    return out


@dataclass
class Estimate:
    episodes: int
    seconds: float
    sentence: str


def estimate(s_per_ep: float, n: int, n_stress: int, axes: int, severities: int) -> Estimate:
    episodes = n + axes * severities * n_stress
    seconds = episodes * s_per_ep
    minutes = max(1, round(seconds / 60))
    when = f"about {minutes} min" if minutes < 120 else f"about {seconds / 3600:.1f} h"
    sentence = f"A default run is {episodes:,} episodes: {when} at {s_per_ep:.1f} s per episode."
    return Estimate(episodes, seconds, sentence)
