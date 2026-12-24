"""scripts/audit_hub_sample.py, offline: the draw is repeatable, every dataset is accounted for, a
rate limit is retried and never counted as a broken dataset."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "audit_hub_sample.py"
spec = importlib.util.spec_from_file_location("audit_hub_sample", SCRIPT)
hub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub)

LISTED = [{"id": f"o/d{i:03}", "sha": f"{i:040x}", "downloads": i % 50, "createdAt": "2026-01-02T"}
          for i in range(200)]  # fmt: skip
ENTRY = {"id": "o/d", "sha": "a" * 40, "group": "random", "created": "2026-01-02"}


def test_the_draw_is_repeatable_and_has_no_repeats():
    a = hub.draw(LISTED, 20, 30, 0)
    assert a == hub.draw(LISTED[::-1], 20, 30, 0)  # the listing's order doesn't matter
    assert len({d["id"] for d in a}) == 50
    assert [d["group"] for d in a].count("popular") == 20
    assert min(int(d["id"][3:]) % 50 for d in a if d["group"] == "popular") == 45
    assert a != hub.draw(LISTED, 20, 30, 1)


@pytest.mark.parametrize("message,reason", [
    ("o/d: a LeRobot v2.1 dataset with no meta/stats.json (v2.1 keeps", "per-episode"),
    ("o/d: a LeRobot v3.0 dataset with no meta/stats.json, so there", "another version"),
    ("o/d meta/info.json: HTTP 404 Not Found", "no meta/info.json"),
    ("o/d meta/modality.json: HTTP 401 Unauthorized", "gated"),
    ("o/d meta/info.json is not valid JSON: x", "malformed"),
    ("o/d meta/info.json: HTTP 503 Service Unavailable", "network"),
])  # fmt: skip
def test_why_a_dataset_could_not_be_read(message, reason):
    assert reason in hub.reason(message)


def test_a_rate_limit_is_retried_and_a_missing_file_is_not(monkeypatch):
    calls = []

    def audit(link):
        calls.append(link)
        if len(calls) < 3:
            raise OSError("o/d meta/info.json: HTTP 429 Too Many Requests")
        return "lerobot", []

    monkeypatch.setattr(hub, "audit_path", audit)
    assert hub.check(ENTRY, waits=(0, 0, 0))["findings"] == []
    assert calls == [f"https://huggingface.co/datasets/o/d/tree/{'a' * 40}"] * 3

    def gone(link):
        calls.append(link)
        raise OSError("o/d meta/info.json: HTTP 404 Not Found")

    calls.clear()
    monkeypatch.setattr(hub, "audit_path", gone)
    assert hub.check(ENTRY, waits=(0, 0, 0))["unreadable"] == "no meta/info.json"
    assert len(calls) == 1


def _f(issue, feature, text=""):
    return {"issue": issue, "feature": feature, "text": text}


def test_the_summary_accounts_for_every_dataset_and_a_rerun_repeats_it(monkeypatch, tmp_path):
    findings = {
        "o/d001": [_f("impossible_camera_std", "observation.images.a")] * 2,
        "o/d002": [_f("near_zero_std", "action"), _f("near_zero_std", "observation.state")],
        "o/d003": [_f("bad_names", "action")],
    }

    def audit(link):
        name = "/".join(link.split("/")[4:6])
        if name == "o/d004":
            raise OSError("o/d004 meta/info.json: HTTP 404 Not Found")
        return "lerobot", findings.get(name, [])

    monkeypatch.setattr(hub, "audit_path", audit)
    monkeypatch.setattr(hub, "hub_list", lambda: LISTED[:10])
    out, again = tmp_path / "a.json", tmp_path / "b.json"
    assert hub.main(["--out", str(out), "--popular", "4", "--random", "6"]) == 0
    got = json.loads(out.read_text())
    every = got["all"]
    assert every["sampled"] == 10 == every["readable"] + sum(every["unreadable"].values())
    assert every["any_finding"]["k"] == 3 and every["any_finding"]["n"] == 9
    assert {k: v["k"] for k, v in every["by_kind"].items()} == {
        "camera stats": 1, "action joint that never moves": 1,
        "state or action normalization": 1, "names only": 1,
    }  # fmt: skip
    assert every["impossible_camera_std"]["uploaded_before_fix"]["k"] == 1
    assert every["impossible_camera_std"]["uploaded_after_fix"]["n"] == 0
    assert len(got["datasets"]) == 10

    assert hub.main(["--rerun", str(out), "--out", str(again)]) == 0
    assert again.read_text() == out.read_text()
