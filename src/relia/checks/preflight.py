"""Check a lerobot-eval command for the setup traps that fake its number, before it runs.

Every check comes from a public lerobot issue where a misconfigured eval produced a wrong number
with nothing in the log. It reads the command line and the checkpoint's `config.json` only: no
torch, no simulator, nothing is run. Env facts are lerobot 0.7.1's defaults.
Standard library only.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from relia.core.check import LANGUAGE_POLICIES

ISSUES = "https://github.com/huggingface/lerobot/issues/"
SLOT_POLICIES = {"pi0", "pi05", "smolvla"}  # pack present cameras first, blanks after (#5118)


@dataclass(frozen=True)
class EnvFacts:
    size: tuple[int, int]  # (height, width) the env renders by default
    cameras: tuple[str, ...]  # policy-side image keys the env produces
    instruction: bool  # whether the env sends a real language instruction for every task
    task: str = ""  # the default --env.task


# lerobot 0.7.1 (v0.7.1): envs/configs.py and the gym packages.
ENV_FACTS = {
    "libero": EnvFacts((360, 360), ("observation.images.image", "observation.images.image2"), True),
    "aloha": EnvFacts((480, 640), ("observation.images.top",), False, "AlohaInsertion-v0"),
    "pusht": EnvFacts((96, 96), ("observation.image",), False, "PushT-v0"),
    # MetaworldEnv renders MuJoCo's 480x480 whatever size is asked (#5830), and its config has
    # no observation_width/height; the instruction comes from TASK_DESCRIPTIONS.
    "metaworld": EnvFacts((480, 480), ("observation.image",), True, "metaworld-push-v3"),
    # RoboCasa's cameras are named by --env.camera_name (comma-separated); the instruction is
    # the episode's "lang".
    "robocasa": EnvFacts(
        (256, 256),
        tuple(
            f"observation.images.robot0_{c}"
            for c in ("agentview_left", "eye_in_hand", "agentview_right")
        ),
        True,
        "CloseFridge",
    ),
}
# Tasks that lerobot 0.7.1 sends their reference dataset's instruction (#5390); any other ALOHA
# or PushT task still gets its gym id, as every task did in 0.7.0 and earlier (#5373).
INSTRUCTED_SINCE_071 = {"AlohaTransferCube-v0", "AlohaInsertion-v0", "PushT-v0"}
# Policies whose tokenizer loads custom code only with --policy.trust_remote_code=true (#5384).
CUSTOM_CODE_POLICIES = {"pi0_fast", "fineart_vla", "wall_x"}


def _env_cameras(env: str, facts: EnvFacts, args: dict[str, str]) -> tuple[str, ...]:
    """The image keys the env produces: RoboCasa's follow --env.camera_name."""
    names = args.get("env.camera_name", "")
    if env == "robocasa" and names.strip():
        return tuple(f"observation.images.{n.strip()}" for n in names.split(",") if n.strip())
    return facts.cameras


@dataclass(frozen=True)
class Warning_:
    issue: str  # lerobot issue number ("#5185"), or a short tag for generic checks
    text: str

    def line(self) -> str:
        if self.issue.startswith("#"):
            return f"- lerobot {self.issue}: {self.text} ({ISSUES}{self.issue[1:]})"
        return f"- {self.text}"


def parse(cmd: list[str]) -> dict[str, str]:
    """Flags of a lerobot-eval command line, as `--key=value` or `--key value` (draccus reads
    both). A flag followed by another flag, or last, has the value ""."""
    out = {}
    i = 0
    while i < len(cmd):
        a = cmd[i]
        i += 1
        if not a.startswith("--"):
            continue
        if "=" in a:
            k, v = a[2:].split("=", 1)
        elif i < len(cmd) and not cmd[i].startswith("--"):
            k, v = a[2:], cmd[i]
            i += 1
        else:
            k, v = a[2:], ""
        out[k] = v
    return out


def _int_flag(args: dict[str, str], key: str, default: int) -> int:
    """A whole-number flag above zero, or `default` when it isn't given."""
    if key not in args:
        return default
    try:
        n = int(args[key])
    except ValueError:
        raise ValueError(f"--{key} must be a whole number, got {args[key]!r}") from None
    if n <= 0:
        raise ValueError(f"--{key} must be above zero, got {n}")
    return n


HUB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def hub_repo(text: str, kind: str = "model") -> tuple[str, str] | None:
    """(owner/name, revision) for a Hugging Face Hub id or a pasted huggingface.co link to a repo
    of this kind ("model": huggingface.co/<owner>/<name>, "dataset":
    huggingface.co/datasets/<owner>/<name>), with an optional trailing / or /tree/<revision>.
    None when the text is neither an id nor a link (the caller says what it expected). Raises
    ValueError for any other link: another host or scheme, a user, a port, '..', a query or an
    encoded character, so no request ever goes anywhere but huggingface.co."""
    t = text.strip().removesuffix("/")  # tab completion and copied links add one
    if "://" not in t:
        return (t, "main") if HUB_ID.fullmatch(t) and ".." not in t else None
    from urllib.parse import urlsplit

    page = "datasets/<owner>/<name>" if kind == "dataset" else "<owner>/<name>"
    bad = ValueError(
        f"{text!r}: only https://huggingface.co/{page} links (or a Hugging Face Hub id, "
        "owner/name) are read"
    )
    try:
        u = urlsplit(t)
    except ValueError:
        raise bad from None
    if (u.scheme, u.netloc) != ("https", "huggingface.co") or u.query or u.fragment:
        raise bad
    if "%" in u.path or ".." in u.path or "\\" in u.path:
        raise bad
    parts = u.path.lstrip("/").split("/")
    if kind == "dataset":
        if parts[0] != "datasets":
            raise bad
        parts = parts[1:]
    elif parts[0] in ("datasets", "spaces"):
        raise bad
    rev = "main"
    if len(parts) == 4 and parts[2] == "tree" and REVISION.fullmatch(parts[3]):
        rev, parts = parts[3], parts[:2]
    repo = "/".join(parts)
    if len(parts) != 2 or not HUB_ID.fullmatch(repo):
        raise bad
    return repo, rev


def load_config(path: str) -> dict:
    """A checkpoint's config.json, from a local folder, a Hugging Face Hub id or a pasted
    huggingface.co model link."""
    p = Path(path)
    if (p / "config.json").exists():
        return json.loads((p / "config.json").read_text())
    hub = hub_repo(path, "model")
    if hub is None:
        raise ValueError(
            "not a local folder with config.json or a Hugging Face Hub ID (owner/name): "
            f"{path.removesuffix('/')!r}"
        )
    url = f"https://huggingface.co/{hub[0]}/resolve/{hub[1]}/config.json"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def _rename_map(text: str) -> dict[str, str]:
    """`--rename_map` as JSON, or as `{a: b, c: d}` once a shell has stripped its quotes."""
    if not text:
        return {}
    try:
        return dict(json.loads(text))
    except TypeError:  # valid JSON, but not a mapping
        return {}
    except ValueError:
        pairs = (p.split(":", 1) for p in text.strip("{} ").split(",") if ":" in p)
        return {k.strip(" '\""): v.strip(" '\"") for k, v in pairs}


def _gym_id_prompt(args: dict[str, str], config: dict) -> str | None:
    """The task whose language policy is sent its gym id as the instruction (#5373), or None."""
    facts = ENV_FACTS.get(args.get("env.type", ""))
    if not facts or facts.instruction or config.get("type") not in LANGUAGE_POLICIES:
        return None
    if "env.instruction" in args:
        return None
    return args.get("env.task") or facts.task


def lerobot_before_071() -> bool:
    """Whether the lerobot installed here is older than 0.7.1. Not installed: unknown, so False
    (the eval may run on another machine; the note then says what older versions do)."""
    try:
        version = importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError:
        return False
    parts = re.findall(r"\d+", version)[:3]
    return tuple(int(x) for x in parts) < (0, 7, 1)


def _size(shape: list) -> tuple[int, int]:
    """(height, width) of an image feature: [C, H, W] as lerobot writes it, or [H, W, C] as some
    published checkpoints declare it."""
    channels = (1, 3, 4)
    last = shape[0] not in channels and shape[2] in channels
    return (shape[0], shape[1]) if last else (shape[1], shape[2])


def _true(value: str | None) -> bool:
    return (value or "").strip().lower() in {"true", "1", "yes", "on"}


def _interval_half_width(n: int, p: float = 0.8) -> float:
    return 1.96 * math.sqrt(p * (1 - p) / n) * 100


def _action_shape(config: dict) -> list | None:
    """The action shape the checkpoint declares, or None when it can't be read."""
    out = config.get("output_features")
    action = out.get("action") if isinstance(out, dict) else None
    return action.get("shape") if isinstance(action, dict) else None


def preflight(cmd: list[str], config: dict) -> list[Warning_]:
    """Warnings for one lerobot-eval command and its checkpoint config."""
    args = parse(cmd)
    env = args.get("env.type", "")
    facts = ENV_FACTS.get(env)
    ptype = config.get("type", "")
    images = {
        k: v.get("shape")
        for k, v in (config.get("input_features") or {}).items()
        # X-VLA pads to a fixed camera count with empty_camera_* slots it fills itself.
        if "image" in k and "empty_camera" not in k and len(v.get("shape") or []) == 3
    }
    out: list[Warning_] = []

    task = _gym_id_prompt(args, config)
    if task and (task not in INSTRUCTED_SINCE_071 or lerobot_before_071()):
        if task in INSTRUCTED_SINCE_071:
            why = "the lerobot installed here is older than 0.7.1"
        else:
            why = (
                f"lerobot 0.7.1 sends a real one only for {', '.join(sorted(INSTRUCTED_SINCE_071))}"
            )
        out.append(
            Warning_(
                "#5373",
                f"{ptype} reads a language instruction, but lerobot's {env} env sends the gym id "
                f"{task} instead ({why}); SmolVLA scored 0 of 50 on ALOHA that way. Pass the "
                "training instruction with --env.instruction, or upgrade lerobot to 0.7.1.",
            )
        )
    renamed_map = _rename_map(args.get("rename_map", ""))
    targets = list(renamed_map.values())
    twice = sorted({t for t in targets if targets.count(t) > 1})
    if twice:
        sources = [k for k, v in renamed_map.items() if v == twice[0]]
        out.append(
            Warning_(
                "#5316",
                f"--rename_map sends {' and '.join(sources)} to the same name {twice[0]}: lerobot "
                "0.7.0 and earlier silently keep only one of them, and 0.7.1 stops with an "
                "error. Give each key its own name.",
            )
        )
    server = Path(cmd[0]).name if cmd else ""
    if "trust_remote_code" in args and server != "lerobot-env-server":
        out.append(
            Warning_(
                "#5276",
                "lerobot 0.7.1 removed lerobot-eval's --trust_remote_code and stops on it: pass "
                "--env.trust_remote_code=true for an EnvHub environment, or "
                "--policy.trust_remote_code=true for a policy's custom code.",
            )
        )
    if ptype in CUSTOM_CODE_POLICIES:
        flag = "model" if server == "lerobot-policy-server" else "policy"
        if not _true(args.get(f"{flag}.trust_remote_code")):
            out.append(
                Warning_(
                    "#5384",
                    f"{ptype}'s tokenizer runs custom code, and since lerobot 0.7.1 it loads only "
                    "with your consent, which the checkpoint can't give: review that code, then "
                    f"pass --{flag}.trust_remote_code=true.",
                )
            )
    if env == "metaworld" and images:
        sizes = sorted({_size(v) for v in images.values()})
        flags = [f"--{k}" for k in ("env.observation_width", "env.observation_height") if k in args]
        if flags or any(hw != facts.size for hw in sizes):
            th, tw = next((hw for hw in sizes if hw != facts.size), sizes[0])
            said = (
                f"{' and '.join(flags)} can't change that: lerobot's metaworld config has no such "
                "field, and MetaworldEnv ignores the size it is given"
                if flags
                else "and no flag changes it"
            )
            trained = (
                f"the checkpoint was trained on {th}x{tw} images, "
                if (th, tw) != facts.size
                else ""
            )
            out.append(
                Warning_(
                    "#5830",
                    f"{trained}lerobot's Meta-World env renders 480x480 whatever is asked; {said}. "
                    "What the policy does with another size depends on its own preprocessing, so "
                    "check it before trusting the number, or retrain on 480x480 frames.",
                )
            )
    if facts and images and ptype == "smolvla" and env != "metaworld":  # measured on SmolVLA
        h = _int_flag(args, "env.observation_height", facts.size[0])
        w = _int_flag(args, "env.observation_width", facts.size[1])
        trained = {_size(s) for s in images.values()}
        if (h, w) not in trained:
            th, tw = sorted(trained)[0]
            out.append(
                Warning_(
                    "#5185",
                    f"the checkpoint was trained on {th}x{tw} images, the {env} env renders "
                    f"{h}x{w}: one SmolVLA LIBERO checkpoint scored 0/20 vs 6/20 on that mismatch "
                    "(lerobot/smolvla_libero moved 2 points or less over 400 paired episodes). "
                    f"Pass --env.observation_height={th} --env.observation_width={tw}.",
                )
            )
    if facts and images:
        renamed = renamed_map
        env_cams = _env_cameras(env, facts, args)
        produced = {renamed.get(k, k) for k in env_cams}
        missing = sorted(set(images) - produced)
        cams = [  # every image slot, in the checkpoint's order, padding included
            k for k, v in (config.get("input_features") or {}).items()
            if "image" in k and len(v.get("shape") or []) == 3
        ]  # fmt: skip
        later = [k for i, k in enumerate(cams) if k in produced and any(
            m not in produced for m in cams[:i])]  # fmt: skip
        if ptype in SLOT_POLICIES and later:
            gap = next(m for m in cams if m not in produced)
            out.append(
                Warning_(
                    "#5118",
                    f"{gap} is missing and comes before {later[0]} in the checkpoint's camera "
                    f"order: {ptype} packs the cameras it gets into the first slots, so "
                    f"{later[0]} is read in {gap}'s slot, with no error. Map every camera, or "
                    "leave out only the last one.",
                )
            )
        if missing:
            out.append(
                Warning_(
                    "#4578",
                    f"the checkpoint expects {', '.join(missing)}, which the {env} env doesn't "
                    f"produce (it gives {', '.join(env_cams)}); pass --rename_map mapping "
                    "them. A saved rename map is replaced by the empty CLI default in 0.6.",
                )
            )
    steps = _int_flag(args, "policy.n_action_steps", int(config.get("n_action_steps") or 0))
    chunk = config.get("chunk_size")
    # measured at 50 steps against 10: a chunk of 10 or less is already short, and can't play 10
    if ptype == "smolvla" and env == "libero" and chunk and steps == chunk and chunk > 10:
        out.append(
            Warning_(
                "#4614",
                f"n_action_steps is {steps}, the whole chunk: on libero_object that cost SmolVLA "
                "19 points (71% vs 90% at 10 steps, 800 paired episodes on 200 starting "
                "states, 95% interval +14 to +25), and libero_spatial 15. "
                "Pass --policy.n_action_steps=10.",
            )
        )
    if ptype == "xvla" and env == "libero" and _action_shape(config) == [7]:
        out.append(
            Warning_(
                "control",
                "this X-VLA predicts LIBERO's own 7 action numbers, not the 20 of "
                "lerobot/xvla-libero. lerobot 0.7.1 stops on it: its X-VLA step for LIBERO sends "
                "9 state numbers and wants at least 10 action numbers, and no flag switches that "
                "step off. LIBERO's datasets store relative actions, so keep the env's "
                "default, relative control: with lerobot's X-VLA step switched off, "
                "bensturgis/xvla-libero-07 scored 69/100 that way on libero_spatial, and 2/100 "
                "on the same starting states with absolute control.",
            )
        )
    elif ptype == "xvla" and env == "libero" and args.get("env.control_mode") != "absolute":
        out.append(
            Warning_(
                "control",
                "lerobot's X-VLA docs evaluate LIBERO with absolute control, but the env defaults "
                "to relative: it scored 0/100 that way on libero_spatial and on libero_object, vs "
                "92/100 and 100/100 on the same starting states with absolute control. "
                "Pass --env.control_mode=absolute.",
            )
        )
    if ptype.startswith("molmoact"):
        device = args.get("policy.device") or args.get("model.device") or config.get("device")
        dtype = str(args.get("policy.dtype") or config.get("dtype") or "bfloat16")
        if device == "mps" and "float32" not in dtype:
            out.append(
                Warning_(
                    "#5375",
                    f"{ptype} in {dtype} on Apple Silicon (mps) runs without an error but its "
                    "actions came out up to 26.5 degrees off CPU float32 for the same input; "
                    "float32 on mps matched CPU exactly. Pass --policy.dtype=float32.",
                )
            )
    empty = sorted(k for k in (config.get("input_features") or {}) if "empty_camera" in k)
    if server == "lerobot-policy-server" and ptype in {"pi0", "pi05"} and empty:
        names = ", ".join(k.split(".")[-1] for k in empty)
        out.append(
            Warning_(
                "#5525",
                f"lerobot-policy-server makes clients send {names} and then reads it as a real "
                "camera (mask on), where lerobot-eval masks it out; and its sampling can't be "
                "seeded, so the same observations give different chunks run to run. Compare "
                "served and in-process numbers on paired episodes, not one run each.",
            )
        )
    n = _int_flag(args, "eval.n_episodes", 50)
    if env == "libero" and n > 50:
        out.append(
            Warning_(
                "starts",
                f"{n} episodes per task, but a LIBERO task has 50 starting states and --seed "
                "doesn't pick them (episode i gets state i mod 50), so episodes past the 50th "
                "replay them, as does a second run with another --seed. Outcomes repeat on a "
                "starting state, so an interval that counts episodes is too narrow; relia "
                "import records each episode's starting state and counts those.",
            )
        )
    if n < 50:
        out.append(
            Warning_(
                "episodes",
                f"{n} episodes per task give a 95% interval about ±{_interval_half_width(n):.0f} "
                "points wide at 80% success; to compare two checkpoints, relia race-eval runs "
                "only as many as the answer needs.",
            )
        )
    for key in ("policy.path", "model.repo_or_path"):
        link = args.get(key, "")
        if "://" in link and (hub := hub_repo(link, "model")):
            rev = "" if hub[1] == "main" else f" (and --policy.revision={hub[1]} if it takes one)"
            out.append(
                Warning_(
                    "hub-link",
                    f"--{key} is a huggingface.co link; relia read it, but lerobot loads a Hub "
                    f"id and stops on a link. Pass --{key}={hub[0]}{rev}.",
                )
            )
    return out


# The official checkpoint #5755 checked weight by weight: its last layer's k_proj/v_proj moved
# like the other layers', so it was trained before the freeze.
_TRAINED_BEFORE_5755 = {"lerobot/smolvla_libero"}


def notes(cmd: list[str], config: dict) -> list[Warning_]:
    """Open lerobot bugs worth knowing about for this command that don't make its number wrong:
    printed by check-eval, never counted as traps (so --strict, guard and race-eval ignore them)."""
    args = parse(cmd)
    out: list[Warning_] = []
    path = args.get("policy.path") or args.get("model.repo_or_path") or ""
    if (
        config.get("type") == "smolvla"
        and config.get("train_expert_only") is False
        and path not in _TRAINED_BEFORE_5755
    ):
        out.append(
            Warning_(
                "#5755",
                "this SmolVLA was fine-tuned with the whole VLM (train_expert_only=False). If "
                "that was with lerobot 0.6.1 to 0.7.1, the last VLM layer's k_proj/v_proj, which "
                "the action expert reads, stayed frozen, so it trained less than the recipe "
                "intends. The eval still measures this checkpoint as it is.",
            )
        )
    task = _gym_id_prompt(args, config)
    if task in INSTRUCTED_SINCE_071 and not lerobot_before_071():
        out.append(
            Warning_(
                "#5373",
                f"lerobot 0.7.1 sends {task} its reference dataset's instruction. On lerobot "
                "0.7.0 and earlier it sends the gym id instead, and a language policy scores "
                "about 0: upgrade, or pass the training instruction with --env.instruction.",
            )
        )
    if cmd and Path(cmd[0]).name == "lerobot-policy-server":
        tf32 = args.get("model.tf32")
        setting = f"model.tf32={tf32.capitalize()}" if tf32 else "the TF32 setting (model.tf32)"
        out.append(
            Warning_(
                "#5549",
                f"the server's artifact pin leaves out {setting}, so two deployments that differ "
                "only in TF32 get the same pin, while their outputs can differ on CUDA. Record "
                "the setting with the results when comparing served runs.",
            )
        )
    return out
