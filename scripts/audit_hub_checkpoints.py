"""What do public LeRobot checkpoints ask of whoever evaluates them? Reads the config.json of a
sample of Hugging Face Hub models tagged lerobot (no weights, nothing is run) and accounts for
every one of them.

Two questions, kept apart because most checkpoints were trained for somebody's own robot:
- what the config itself says, on the most downloaded models and on models drawn at random;
- which known traps the plain `lerobot-eval --policy.path=<id> --env.type=<env>` would hit, only
  on models drawn at random from those whose card names a simulated benchmark dataset that relia
  knows the env of. `relia check-eval` judges the command, as for lerobot 0.7.1.
Each config is read at the commit the Hub listed, so --rerun gives the same answers later.

Usage: python scripts/audit_hub_checkpoints.py --out docs/hub-checkpoint-audit.json [--details F]
       python scripts/audit_hub_checkpoints.py --rerun docs/hub-checkpoint-audit.json --out F
--details writes every model's config facts and traps, for checking by hand; it is not committed."""

from __future__ import annotations

import argparse
import datetime
import http.client
import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_hub_sample import RETRY, WAITS, share

from relia.checks import preflight as pf

QUERY = (
    "https://huggingface.co/api/models?filter=lerobot&sort=createdAt&direction=-1&limit=1000"
    "&expand[]=sha&expand[]=downloads&expand[]=tags"
)
ROW = ("id", "sha", "group", "env")
# the simulated benchmark a training dataset stands for; a real robot's "pusht" is not one
BENCHMARKS = [
    (r"[^/]+/(lerobot_)?libero[\w.-]*", "libero", ""),
    (r"lerobot/pusht(_image)?", "pusht", ""),
    (r"lerobot/aloha_sim_transfer_cube\w*", "aloha", "AlohaTransferCube-v0"),
    (r"lerobot/aloha_sim_insertion\w*", "aloha", "AlohaInsertion-v0"),
    (r"lerobot/metaworld_mt50", "metaworld", ""),
]
STATE_SIZE = {"libero": 8, "pusht": 2, "aloha": 14, "metaworld": 4}  # what each env sends
# policy type -> the fields its config class has in lerobot 0.7.1; any other type or field stops it.
# From PreTrainedConfig.get_known_choices() and dataclasses.fields() of each class.
LEROBOT_FIELDS = {
    name: {"type", *fields.split()}
    for name, fields in json.loads(
        (Path(__file__).parent / "lerobot-0.7.1-policy-fields.json").read_text()
    ).items()
}
REASONS = [
    ("no config.json", r"HTTP (Error )?404"),
    ("gated: needs an accepted agreement", r"HTTP (Error )?40[13]"),
    ("malformed config.json", r"JSONDecodeError|not a JSON object"),
    ("not a policy config (no type or input_features)", r"no policy type"),
]


def hub_list() -> list[dict]:
    url, out = QUERY, []
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            out += json.load(r)
            nxt = re.search(r'<([^>]+)>; rel="next"', r.headers.get("link") or "")
        url = nxt and nxt.group(1)
    return list({d["id"]: d for d in out}.values())


def benchmark(tags: list[str]) -> str:
    """ "env" or "env:task" when every dataset on the model's card is one simulated benchmark;
    "" when none is named, one is unknown, or they are of different envs."""
    found = set()
    for name in (t[len("dataset:") :] for t in tags if t.startswith("dataset:")):
        hit = next((f"{e}:{t}" if t else e for pat, e, t in BENCHMARKS
                    if re.fullmatch(pat, name, re.IGNORECASE)), "")  # fmt: skip
        found.add(hit)
    return found.pop() if len(found) == 1 else ""


def draw(listed: list[dict], popular: int, at_random: int, bench: int, seed: int) -> list[dict]:
    """The sample, each {"id", "sha", "group", "env"}. No model is in two groups. Sorted by id
    before each draw, so the same list and seed give the same sample."""
    ranked = sorted(listed, key=lambda d: (-(d.get("downloads") or 0), d["id"]))
    top, rest = ranked[:popular], sorted(ranked[popular:], key=lambda d: d["id"])
    rng = random.Random(seed)
    drawn = rng.sample(rest, min(at_random, len(rest)))
    taken = {d["id"] for d in top + drawn}
    pool = [d for d in rest if d["id"] not in taken and benchmark(d.get("tags") or [])]
    simulated = rng.sample(pool, min(bench, len(pool)))
    return [
        {"id": d["id"], "sha": d["sha"], "group": g, "env": benchmark(d.get("tags") or [])}
        for g, ds in (("popular", top), ("random", drawn), ("benchmark", simulated))
        for d in ds
    ]


def command(entry: dict) -> list[str]:
    """The plain eval command for a benchmark checkpoint: nothing but the policy and the env."""
    env, _, task = entry["env"].partition(":")
    cmd = ["lerobot-eval", f"--policy.path={entry['id']}", f"--env.type={env}"]
    return cmd + ([f"--env.task={task}"] if task else [])


def facts(config: dict) -> list[str]:
    """What the config says about itself, whatever env it is evaluated in."""
    out = []
    chunk = config.get("chunk_size")
    if chunk and chunk == config.get("n_action_steps"):
        out.append("plays its whole action chunk")
    if config.get("type") == "smolvla" and config.get("train_expert_only") is False:
        out.append("smolvla fine-tuned with the whole VLM (lerobot #5755)")
    if config.get("type") in pf.CUSTOM_CODE_POLICIES:
        out.append("tokenizer needs custom code (lerobot #5384)")
    if any("empty_camera" in k for k in config.get("input_features") or {}):
        out.append("has padded camera slots")
    return out


def refused(config: dict) -> bool:
    """Whether lerobot 0.7.1 can't read this config at all: a policy type it doesn't have, a field
    its config class doesn't have (both usual for a fork), or GR00T N1.5, which it removed."""
    known = LEROBOT_FIELDS.get(config["type"])
    if known is None or not config.keys() <= known:
        return True
    return config["type"] == "groot" and config.get("tokenizer_assets_repo") is not None


def stops(env: str, config: dict) -> bool:
    """Whether lerobot 0.7.1 refuses the plain command before its first episode: it must be able to
    read the config; it wants every camera the checkpoint declares (its own empty_camera slots
    aside) from the env, channel first, and the env's own state size (validate_checkpoint); and
    consent for custom tokenizer code."""
    if refused(config) or config["type"] in pf.CUSTOM_CODE_POLICIES:
        return True
    state = STATE_SIZE[env]
    if (config["type"], env) == ("xvla", "libero"):
        state = 9  # lerobot's X-VLA step for LIBERO sends the rotation as 6 numbers, not 3
    empty = range(config.get("empty_cameras") or 0)
    slots = {f"observation.images.empty_camera_{i}" for i in empty}
    for name, spec in config["input_features"].items():
        shape = (spec or {}).get("shape") or []
        if name in slots:
            continue
        if name == "observation.state":
            if shape != [state]:
                return True
        elif name not in pf.ENV_FACTS[env].cameras or len(shape) != 3 or shape[0] != 3:
            return True
    return False


def check(entry: dict, waits=WAITS) -> dict:
    """One model's facts, and its traps when it has a benchmark; or why it could not be read."""
    link = f"https://huggingface.co/{entry['id']}/tree/{entry['sha']}"
    for wait in (*waits, None):
        try:
            config = pf.load_config(link)
            if not isinstance(config, dict):
                raise ValueError("not a JSON object")
            features = config.get("input_features")
            shaped = isinstance(features, dict) and all(
                isinstance(v, dict) for v in features.values()
            )
            if not (isinstance(config.get("type"), str) and features and shaped):
                raise ValueError("no policy type")
            env = entry["env"].partition(":")[0]
            traps = pf.preflight(command(entry), config) if entry["env"] else []
            return {**entry, "type": config["type"], "facts": facts(config),
                    "traps": [[w.issue, w.text] for w in traps], "config": config,
                    "stops": bool(env) and stops(env, config)}  # fmt: skip
        except (ValueError, OSError, http.client.HTTPException) as exc:
            message = f"{type(exc).__name__}: {exc}"
        if wait is None or not RETRY.search(message.replace("HTTP Error", "HTTP")):
            break
        time.sleep(wait)
    why = next((name for name, pat in REASONS if re.search(pat, message)), "network or other")
    return {**entry, "unreadable": why, "message": message}


def summarize(results: list[dict], traps: bool = False) -> dict:
    """Counts for one group. Every model is in `readable` or in `unreadable`."""
    read = [r for r in results if "facts" in r]
    out = {
        "sampled": len(results),
        "owners": len({r["id"].split("/")[0] for r in results}),
        "readable": len(read),
        "unreadable": dict(Counter(r["unreadable"] for r in results if "facts" not in r)
                           .most_common()),
        "policy_types": dict(Counter(r["type"] for r in read).most_common()),
        "facts": {f: share(k, len(read)) for f, k in
                  Counter(f for r in read for f in r["facts"]).most_common()},
    }  # fmt: skip
    if traps:
        out["envs"] = {}
        for env in sorted({r["env"].split(":")[0] for r in read}):
            of = [r for r in read if r["env"].split(":")[0] == env]
            runs = [r for r in of if not r["stops"]]
            by_trap = Counter(i for r in runs for i in {t[0] for t in r["traps"]})
            out["envs"][env] = {
                "lerobot_stops_with_an_error": share(len(of) - len(runs), len(of)),
                "runs_with_a_known_trap": share(sum(bool(r["traps"]) for r in runs), len(of)),
                "runs_with_a_known_trap_by_trap": {
                    i: share(k, len(of)) for i, k in by_trap.most_common()
                },
                "runs_with_no_known_trap": share(sum(not r["traps"] for r in runs), len(of)),
                "policy_types": dict(Counter(r["type"] for r in of).most_common()),
            }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True, help="the summary JSON to write")
    ap.add_argument("--details", help="also write every model's facts and traps here")
    ap.add_argument("--rerun", help="check the models and commits of an earlier summary")
    ap.add_argument("--popular", type=int, default=100)
    ap.add_argument("--random", type=int, default=100)
    ap.add_argument("--benchmark", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    pf.lerobot_before_071 = lambda: False  # judge for 0.7.1, whatever is installed here
    if args.rerun:
        old = json.loads(Path(args.rerun).read_text())
        how = old["sampling"]
        sample = [dict(zip(ROW, row, strict=True)) for row in old["models"]]
    else:
        listed = hub_list()
        sample = draw(listed, args.popular, args.random, args.benchmark, args.seed)
        how = {"query": QUERY, "listed": len(listed),
               "listed_with_a_benchmark": sum(bool(benchmark(d.get("tags") or [])) for d in listed),
               "popular": args.popular, "random": args.random, "benchmark": args.benchmark,
               "seed": args.seed,
               "date_utc": f"{datetime.datetime.now(datetime.UTC):%Y-%m-%d}"}  # fmt: skip
    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        for r in pool.map(check, sample):
            results.append(r)
            if len(results) % 50 == 0:
                print(f"{len(results)}/{len(sample)}", file=sys.stderr)
    out = {"sampling": how}
    for g in ("popular", "random", "benchmark"):
        out[g] = summarize([r for r in results if r["group"] == g], traps=g == "benchmark")
    out["models"] = [[r[k] for k in ROW] for r in sample]
    text = json.dumps(out, indent=1)
    text = re.sub(r"\[\s+([^][{}]+?)\s+\]", lambda m: f"[{re.sub(r'\s+', ' ', m[1])}]", text)
    Path(args.out).write_text(text + "\n")
    if args.details:
        Path(args.details).write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "models"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
