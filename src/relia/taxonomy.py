"""How did an episode fail? Rules over the reward trace, written as data per task.

The tasks used here score progress in stages (ALOHA) or as a continuous fraction (PushT), straight
from the simulator (contact checks for ALOHA, goal coverage for PushT), so they report exactly what
the simulator measures. For ALOHA that is narrower than it sounds: the reward only counts contact
between the cube and one gripper finger per arm (human review: 3 of 5 "never touched" episodes did
touch the cube). So relia also records, per episode, contact between the cube and any robot part and
how far the cube moved; either one makes an episode "touched".

A failure is labelled by the furthest stage held for at least `min_hold` frames (a one-frame
contact blip is a nudge, not a lift; found by human review), and as a drop when the episode held a
stage and then lost it. Tasks without rules get "no rule for this task" instead of a made-up label.
"""

from __future__ import annotations

from collections.abc import Sequence

# Stage rules: reward value -> what was achieved. Failure label = the stage name of the best reward.
STAGES = {
    # gym_aloha TransferCubeTask.get_reward: 1 right finger on cube, 2 lifted, 3 left finger on cube
    # (handover attempted), 4 left holds it off the table (success).
    "AlohaTransferCube-v0": {
        "names": {
            0: "never touched the cube",
            1: "touched the cube, never lifted it",
            2: "lifted the cube, never reached the handover",
            3: "handover started, not completed",
            4: "completed, then lost it",
        },
        "drop_from": 2,
        "min_hold": 2,  # frames a stage must last to count (one frame at 50 Hz is a nudge)
        "blip_floor": 1,  # a shorter blip at any stage still proves gripper contact (stage 1)
        "contact_geom": "red_box",  # relia records contact with any robot part (reward: one finger)
        "moved_mm": 5,  # the cube moving this far across the table means something touched it
    },
    # gym_aloha InsertionTask.get_reward: 1 touching both parts, 2 both lifted, 3 peg touches
    # socket, 4 inserted.
    "AlohaInsertion-v0": {
        "names": {
            0: "never grasped both parts",
            1: "touched both parts, never lifted them",
            2: "lifted both parts, never aligned them",
            3: "aligned, never inserted",
            4: "inserted, then lost it",
        },
        "drop_from": 2,
        "min_hold": 2,
        "blip_floor": 1,
        # relia records any robot part on the peg and the socket at once (reward: one finger each)
        "contact_geom": (("red_peg",), ("socket-1", "socket-2", "socket-3", "socket-4")),
    },
}

# relia's simulated SO-101 pick (so101_sim.SO101Sim.trace): 1 any robot part touches the box,
# 2 the box lifted 2 cm (past what tipping it over raises), 3 lifted 5 cm (success, which ends
# the episode).
SO101_PICK = "so101-sim pick"
STAGES[SO101_PICK] = {
    "names": {
        0: "never touched the box",
        1: "touched the box, never lifted it",
        2: "lifted the box, short of 5 cm",
        3: "lifted it 5 cm, then lost it",
    },
    "drop_from": 2,
    "min_hold": 2,  # two frames at 30 Hz
    "blip_floor": 1,
    "moved_mm": 5,  # the box sliding this far means something pushed it
}


def rule_task(e) -> str:
    """The rules a row is labelled by: rows from the simulated SO-101 carry the operator's own
    task text ("pick up the box"), so they're matched by the robot that made them."""
    return SO101_PICK if (e.setup or {}).get("robot") == "so101-sim" else e.task


# Progress rules: reward is a 0..1 fraction (PushT: block coverage of the goal / 0.95).
PROGRESS = {
    "PushT-v0": {
        "bands": [
            (0.25, "barely moved the block toward the goal"),
            (0.80, "pushed partway, stopped short"),
            (1.01, "near miss: over 80% of the goal covered"),
        ],
        "regress": 0.25,  # lost this much of its best coverage by the end
        "regress_name": "got close, then pushed it back out",
    },
}

NO_RULE = "no rule for this task"


def classify(
    task: str,
    rewards: Sequence[float],
    success: bool,
    contact_hold: int | None = None,
    moved_mm: float | None = None,
) -> str | None:
    """Failure label for one episode, or None when it succeeded.

    `contact_hold` is the longest run of steps any robot part touched the task's object and
    `moved_mm` how far the object moved across the table, both recorded by relia
    (`perturb.Contact`). Any contact, or the object moving, counts as a touch: a nudge is a touch.
    """
    if success:
        return None
    if not rewards:
        return "no steps recorded"
    best, final = max(rewards), rewards[-1]
    if task in STAGES:
        rule = STAGES[task]
        stage = held_stage(rewards, rule.get("min_hold", 1))
        if round(best) > stage:  # only blips above the held stage
            stage = max(stage, min(round(best), rule.get("blip_floor", 0)))
        touched = (contact_hold or 0) >= 1 or (moved_mm or 0) >= rule.get("moved_mm", float("inf"))
        if stage == 0 and touched:
            stage = 1  # touched with a part the reward ignores, or knocked between contact reads
        name = rule["names"].get(stage, f"reached stage {stage}")
        return _dropped(name) if stage >= rule["drop_from"] and round(final) < stage else name
    if task in PROGRESS:
        rule = PROGRESS[task]
        if best - final >= rule["regress"]:
            return rule["regress_name"]
        for upper, name in rule["bands"]:
            if best < upper:
                return name
    return NO_RULE


def held_stage(rewards: Sequence[float], min_hold: int) -> int:
    """Highest stage the reward stayed at or above for `min_hold` consecutive steps."""
    stage = 0
    for s in range(1, round(max(rewards)) + 1):
        run = 0
        for r in rewards:
            run = run + 1 if round(r) >= s else 0
            if run >= min_hold:
                stage = s
                break
        else:
            break  # higher stages can't hold longer than this one
    return stage


def label_source(task: str, contact: bool = False) -> str:
    """One phrase on where a task's failure labels come from, for the report."""
    if task == SO101_PICK:
        return (
            "relia's simulated SO-101: contact between the box and any part of the arm, and how "
            "high the box was lifted"
        )
    if task in STAGES and contact:
        return (
            "the simulator's own stage checks, plus relia's check for contact between the cube and "
            "any part of the robot"
        )
    if task in STAGES:
        return (
            "the simulator's own contact checks between the cube and one gripper finger per arm, "
            "so a touch with any other part of the robot reads as no contact"
        )
    if task in PROGRESS:
        return "the simulator's goal coverage score, so how close it got is exact"
    return ""


def labels(task: str) -> list[str]:
    """Every failure label `classify` can give for a task, for the review page's relabel menu."""
    if task in STAGES:
        rule = STAGES[task]
        names = rule["names"]
        dropped = [_dropped(n) for s, n in names.items() if s >= rule["drop_from"]]
        return list(dict.fromkeys([*names.values(), *dropped]))
    if task in PROGRESS:
        rule = PROGRESS[task]
        return [name for _, name in rule["bands"]] + [rule["regress_name"]]
    return []


def known_tasks() -> list[str]:
    return sorted([*STAGES, *PROGRESS])


def _dropped(name: str) -> str:
    return name if name.endswith("lost it") else f"dropped: {name}"
