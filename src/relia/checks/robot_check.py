"""Before a real-robot session: does the policy get the inputs it was trained on?

Reads the checkpoint's config.json and the robot's planned cameras and joints; connects nothing.
A camera the policy expects but the robot doesn't provide is the expensive mistake: lerobot only
refuses when neither camera set contains the other, so a policy trained on two cameras runs on
one without complaint, and every episode of the session is wasted."""

from __future__ import annotations

from relia.checks.preflight import Warning_
from relia.core.check import LANGUAGE_POLICIES

IMAGES = "observation.images."
SO101_JOINTS = [
    f"{m}.pos"
    for m in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
]


def check_robot(
    config: dict, cameras: dict[str, tuple[int, int]], joints: list[str] = SO101_JOINTS,
    rename: dict[str, str] | None = None,
) -> tuple[list[Warning_], list[Warning_]]:  # fmt: skip
    """(blocking, warnings) for one policy. `cameras` maps each robot camera name to its
    (width, height); `rename` maps a robot feature name to the policy's, as lerobot's
    --rename_map does."""
    rename = rename or {}
    inputs = config.get("input_features") or {}
    outputs = config.get("output_features") or {}
    given = {rename.get(IMAGES + n, IMAGES + n): wh for n, wh in cameras.items()}
    wanted = {k: v.get("shape") for k, v in inputs.items() if k.startswith(IMAGES)}
    empty = int(config.get("empty_cameras") or 0)
    blocking: list[Warning_] = []
    warnings: list[Warning_] = []

    missing = [k for k in wanted if k not in given and "empty_camera" not in k]
    if missing:
        names = ", ".join(k.removeprefix(IMAGES) for k in missing)
        have = ", ".join(cameras) or "none"
        blocking.append(Warning_("camera", (
            f"the policy was trained with camera(s) {names}, and the robot has {have}. Name the "
            f"cameras as in training (--camera {missing[0].removeprefix(IMAGES)}=INDEX); without "
            "them every episode runs on inputs the policy never saw."
        )))  # fmt: skip
    unused = [n for n, _ in cameras.items() if rename.get(IMAGES + n, IMAGES + n) not in wanted]
    if unused and wanted:
        warnings.append(Warning_("camera", (
            f"camera(s) {', '.join(unused)} are not policy inputs; they will be ignored"
        )))  # fmt: skip
    if empty:
        warnings.append(Warning_("camera", (
            f"the policy pads {empty} camera slot(s) with blank images (empty_cameras); "
            "that is how it was trained, not a missing camera"
        )))  # fmt: skip
    for key, shape in wanted.items():
        if key in given and shape and len(shape) == 3:
            w, h = given[key]
            if (shape[2], shape[1]) != (w, h):
                warnings.append(Warning_("size", (
                    f"{key.removeprefix(IMAGES)}: the camera gives {w}x{h}, the policy's input "
                    f"is {shape[2]}x{shape[1]}. Check that it saw this size in training "
                    "(lerobot #5185 reports a large drop from a size change on one model; relia "
                    "measured none on another, so this is a check, not a verdict)."
                )))  # fmt: skip
    for kind, feats, n in (("state", inputs, "observation.state"), ("action", outputs, "action")):
        shape = (feats.get(n) or {}).get("shape")
        if shape and shape[0] != len(joints):
            blocking.append(Warning_(kind, (
                f"the policy's {kind} has {shape[0]} values, the robot has {len(joints)} joints "
                f"({', '.join(joints)}): it was trained on a different robot"
            )))  # fmt: skip
    return blocking, warnings


def _norm(text: str) -> str:
    return " ".join(text.split())


def check_task_prompt(config: dict, prompt: str, demo_tasks: list[str]) -> list[Warning_]:
    """A language-conditioned policy's session prompt against the task strings its training
    dataset records. A VLA given a sentence it never saw in training changes behavior without
    any error, so a differing prompt is worth stopping for. Exact match after collapsing
    whitespace; case counts (tokenizers see it). Policies without a prompt are not checked."""
    if config.get("type") not in LANGUAGE_POLICIES or not demo_tasks:
        return []
    if _norm(prompt) in {_norm(t) for t in demo_tasks}:
        return []
    shown = "; ".join(f'"{t}"' for t in demo_tasks[:3])
    more = f" and {len(demo_tasks) - 3} more" if len(demo_tasks) > 3 else ""
    return [Warning_("prompt", (
        f'the session prompt "{prompt}" is not a task in the training dataset ({shown}{more}). '
        f"A {config.get('type')} policy reads the prompt, so a different sentence can change "
        "what it does; pass --instruction with the training sentence."
    ))]  # fmt: skip


def report_policies(policies: list[str], specs: list[str] | None, rename: str = "") -> bool:
    """Print what check_robot finds for each policy; True when nothing blocks."""
    from relia.checks.camera import parse_cameras
    from relia.checks.preflight import _rename_map, load_config

    cams = {n: wh for n, (_, wh) in parse_cameras(specs).items()}
    ok = True
    for p in policies:
        blocking, warnings = check_robot(load_config(p), cams, rename=_rename_map(rename))
        status = "blocked" if blocking else ("check" if warnings else "ok")
        print(f"{p}: {status}")
        for w in blocking + warnings:
            print(w.line())
        ok = ok and not blocking
    return ok
