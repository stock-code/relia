"""scripts/audit_hub_v21_groot.py, offline: every dataset drawn is accounted for, a rate limit is
retried and never counted as a broken dataset, and a rerun repeats the counts."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "audit_hub_v21_groot.py"
spec = importlib.util.spec_from_file_location("audit_hub_v21_groot", SCRIPT)
hub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub)

FRAME = {f"o{i % 7}/d{i:03}": f"{i:040x}" for i in range(100)}


def test_the_draw_is_repeatable():
    a = hub.draw(FRAME, 20, 0, "groot")
    assert a == hub.draw(dict(reversed(FRAME.items())), 20, 0, "groot")
    assert len({e["id"] for e in a}) == 20 and a != hub.draw(FRAME, 20, 1, "groot")


@pytest.mark.parametrize("message,reason", [
    ("o/d: a LeRobot v2.1 dataset with no meta/stats.json and no meta/episodes", "neither"),
    ("o/d meta/info.json: HTTP 404 Not Found", "no meta/info.json"),
    ("o/d meta/modality.json: HTTP 401 Unauthorized", "gated"),
    ("o/d meta/episodes_stats.jsonl line 1: no stats object", "broken episodes"),
    ("o/d meta/info.json is not valid JSON: x", "malformed"),
    ("o/d meta/info.json: HTTP 503 Service Unavailable", "network"),
])  # fmt: skip
def test_why_a_dataset_could_not_be_read(monkeypatch, message, reason):
    def fail(*a, **k):
        raise OSError(message)

    monkeypatch.setattr(hub.dataset_stats, "_fetch", fail)
    assert reason in hub.check({"id": "o/d", "sha": "a", "group": "groot"}, waits=())["unreadable"]


def test_a_rate_limit_is_retried(monkeypatch):
    calls = []

    def fetch(repo, rev, name, missing_ok=False):
        calls.append(name)
        if len(calls) < 3:
            raise OSError("o/d meta/info.json: HTTP 429 Too Many Requests")
        return {"codebase_version": "v3.0"}

    monkeypatch.setattr(hub.dataset_stats, "_fetch", fetch)
    got = hub.check({"id": "o/d", "sha": "a", "group": "lerobot"}, waits=(0, 0, 0))
    assert got["skipped"] == "another version" and got["version"] == "3.0" and len(calls) == 3


def test_every_dataset_is_accounted_for_and_a_rerun_repeats_it(monkeypatch, tmp_path):
    def f(issue, feature, name=None):
        return {"issue": issue, "feature": feature, "name": name, "text": ""}

    def fetch(repo, rev, name, missing_ok=False):
        n = int(repo[-1])
        if name == "modality.json":
            return {} if n % 2 else None
        if n == 9:
            raise OSError(f"{repo} meta/info.json: HTTP 404 Not Found")
        return {"codebase_version": "v3.0" if n < 4 else "v2.1"}

    def audit(link):
        n = int(link.split("/tree/")[0][-1])
        if n == 5:
            raise ValueError("x: a LeRobot v2.1 dataset with no meta/stats.json and no meta/e")
        found = [f("near_zero_std", "action"), f("bad_names", "action")] if n == 6 else []
        return "lerobot-v2.1", found + [f("near_zero_std", "teleop.x", "action.x[0]")] * (n == 7)

    monkeypatch.setattr(hub, "listed", lambda group: FRAME)
    monkeypatch.setattr(hub.dataset_stats, "_fetch", fetch)
    monkeypatch.setattr(hub.dataset_stats, "audit_path", audit)
    out, again = tmp_path / "a.json", tmp_path / "b.json"
    assert hub.main(["--out", str(out), "--lerobot", "100", "--groot", "50"]) == 0
    got = json.loads(out.read_text())
    a, g = got["lerobot"], got["groot"]
    assert a["skipped"] == {"another version": 40} and a["undetermined"] == {
        "no meta/info.json": 10
    }
    assert a["in_scope"]["k"] == 50 and a["readable"]["k"] == 40
    assert a["unreadable"] == {"neither stats.json nor episodes_stats.jsonl": 10}
    assert a["by_kind"]["action that never or barely moves"]["k"] == 20
    assert a["by_kind"]["names only"]["k"] == 10 and a["any_finding"]["k"] == 20
    assert a["versions"] == {"2.1": 50, "3.0": 40}
    for s in (a, g):
        assert s["sampled"] == (sum(s["skipped"].values()) + sum(s["undetermined"].values())
                                + sum(s["unreadable"].values()) + s["readable"]["k"])  # fmt: skip
    assert hub.main(["--rerun", str(out), "--out", str(again)]) == 0
    assert again.read_text() == out.read_text()
