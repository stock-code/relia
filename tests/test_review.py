"""Human review of failure labels: a stratified queue, a log of verdicts, rule accuracy."""

import json
import threading
import urllib.error
import urllib.request

from test_report import fixed_cell

from relia.core import store
from relia.core.review import accuracy, make_server, queue, read_reviews

DROP = "dropped: lifted the cube, never reached the handover"
TOUCH = "touched the cube, never lifted it"


def failures(tmp_path):
    eps = fixed_cell("act", "baseline", 0.0, 0, 12, fail_rewards=[0, 1, 1, 2, 2, 1])  # 12 dropped
    eps += fixed_cell("act", "noise", 1.0, 0, 3, fail_rewards=[0, 0, 0])  # 3 never touched
    for i, e in enumerate(eps):
        e.seed = 1000 + i
        e.clip = f"clips/{e.axis}_{e.severity:g}_{e.seed}.mp4"
    f = tmp_path / "act" / "episodes.jsonl"
    store.append(f, eps)
    (f.parent / "clips").mkdir()
    return f, eps


def test_queue_samples_every_label_and_skips_reviewed(tmp_path):
    _, eps = failures(tmp_path)
    q = queue(eps, [], per_label=5)
    labels = [e.label for e in q]
    assert labels.count("never touched the cube") == 3  # all of the small class
    assert sum("dropped" in lab for lab in labels) == 5  # capped for the big class
    done = [{"seed": q[0].seed, "axis": q[0].axis, "severity": q[0].severity, "verdict": "confirm"}]
    assert q[0].seed not in {e.seed for e in queue(eps, done, per_label=5)}


def test_accuracy_counts_confirmations_per_rule_label():
    reviews = [
        {"rule_label": "a", "verdict": "confirm"},
        {"rule_label": "a", "verdict": "confirm"},
        {"rule_label": "a", "verdict": "relabel", "label": "b"},
        {"rule_label": "b", "verdict": "confirm"},
    ]
    acc = accuracy(reviews)
    assert (acc["all"].k, acc["all"].n) == (3, 4)
    assert (acc["a"].k, acc["a"].n) == (2, 3)


def test_server_shows_failures_and_logs_a_verdict(tmp_path):
    f, _ = failures(tmp_path)
    srv = make_server(f.parent, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "never touched the cube" in page and "<video" in page
        body = json.dumps(
            {
                "seed": 1012,
                "axis": "noise",
                "severity": 1.0,
                "verdict": "relabel",
                "label": "touched the cube, never lifted it",
                "note": "grazed it",
            }
        )
        req = urllib.request.Request(
            base + "/verdict", data=body.encode(), headers={"Content-Type": "application/json"}
        )
        assert json.loads(urllib.request.urlopen(req).read())["ok"]
    finally:
        srv.shutdown()
    (r,) = read_reviews(f.parent)
    assert r["rule_label"] == "never touched the cube" and r["verdict"] == "relabel"


def test_clips_stream_with_ranges_so_videos_can_seek(tmp_path):
    f, _ = failures(tmp_path)
    data = bytes(range(256)) * 40  # 10,240 bytes
    (f.parent / "clips" / "baseline_0_1000.mp4").write_bytes(data)
    srv = make_server(f.parent, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/clips/baseline_0_1000.mp4"

    def get(rng=None):
        req = urllib.request.Request(url, headers={"Range": rng} if rng else {})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.headers.get("Content-Range"), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Range"), b""

    try:
        assert get() == (200, None, data)
        assert get("bytes=100-199") == (206, "bytes 100-199/10240", data[100:200])
        assert get("bytes=10000-") == (206, "bytes 10000-10239/10240", data[10000:])
        assert get("bytes=-40") == (206, "bytes 10200-10239/10240", data[-40:])
        assert get("bytes=20000-")[:2] == (416, "bytes */10240")
    finally:
        srv.shutdown()


def test_report_shows_rule_accuracy_from_reviews(tmp_path):
    from relia.core.report import write_report

    f, _ = failures(tmp_path)
    rows = [
        {
            "axis": "baseline",
            "severity": 0.0,
            "seed": 1000 + i,
            "rule_label": DROP,
            "verdict": "confirm" if i < 9 else "relabel",
            "label": DROP if i < 9 else TOUCH,
        }
        for i in range(10)
    ]
    (f.parent / "reviews.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = write_report([f], tmp_path / "r.html").read_text()
    assert "Checked by a person" in out and "9 of 10" in out and "left out" not in out
    out_none = write_report([f], tmp_path / "r2.html")
    assert out_none.exists()


def test_review_command_is_wired(tmp_path):
    from relia.cli import main

    try:
        main(["review", "--help"])
    except SystemExit as e:
        assert e.code == 0


def test_a_reviewed_episode_counts_once_with_its_latest_verdict():
    """Real finding: one card clicked six times (3 confirm, 3 relabel) counted as six reviews."""
    ep = {"axis": "baseline", "severity": 0.0, "seed": 1046, "rule_label": "a"}
    other = {"axis": "baseline", "severity": 0.0, "seed": 1047, "rule_label": "a"}
    reviews = [
        {**ep, "verdict": "confirm"},
        {**ep, "verdict": "confirm"},
        {**ep, "verdict": "relabel", "label": "b"},
        {**other, "verdict": "confirm"},
    ]
    acc = accuracy(reviews)
    assert (acc["all"].k, acc["all"].n) == (1, 2)  # 1046 counts once, as relabelled


def test_reviews_that_drove_a_rule_change_are_left_out_of_accuracy(tmp_path):
    """A correction the rules were then changed to match would count as agreement: biased."""
    from relia.cli import main
    from relia.core import store
    from relia.core.report import write_report

    f, eps = failures(tmp_path)
    blip = [0.0] * 20 + [2.0] + [0.0] * 10  # a one-frame "lift": the new rule says touched
    seed = eps[0].seed
    eps[0].rewards, eps[0].label = blip, DROP  # labelled under the old rule
    store.write(f, eps)
    review = {"axis": "baseline", "severity": 0.0, "seed": seed, "rule_label": DROP,
              "verdict": "relabel", "label": TOUCH}  # fmt: skip
    blind = {**review, "seed": eps[1].seed, "verdict": "confirm", "label": DROP}
    (f.parent / "reviews.jsonl").write_text(json.dumps(review) + "\n" + json.dumps(blind) + "\n")
    assert main(["relabel", str(f)]) == 0
    assert store.read(f)[0].label == TOUCH
    out = write_report([f], tmp_path / "r.html").read_text()
    # The review that drove the rule change is left out; the untouched one still counts.
    assert "1 of 1 sampled labels confirmed" in out and "1 review left out" in out


def test_a_confirmed_label_the_rules_later_overturn_counts_against_them(tmp_path):
    """Real finding (seed 1121): a person confirmed 'never touched'; contact data later said
    touched. The rule wasn't fit to that review, so it must count as a disagreement, not vanish."""
    from relia.core import store
    from relia.core.report import write_report

    f, eps = failures(tmp_path)
    nt = next(e for e in eps if e.label == "never touched the cube")
    review = {"axis": nt.axis, "severity": nt.severity, "seed": nt.seed,
              "rule_label": "never touched the cube", "verdict": "confirm"}  # fmt: skip
    (f.parent / "reviews.jsonl").write_text(json.dumps(review) + "\n")
    nt.contact_hold, nt.label = 40, TOUCH  # contact recorded later; the rule now says touched
    store.write(f, eps)
    out = write_report([f], tmp_path / "r.html").read_text()
    assert "0 of 1 sampled labels confirmed" in out and "left out" not in out


def _page(srv) -> str:
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/").read().decode()
    finally:
        srv.shutdown()


def test_failures_without_clips_say_why_nothing_shows(tmp_path):
    # `relia demo` rows have failures but no clips: the page said "Nothing left to review"
    f, eps = failures(tmp_path)
    for e in eps:
        e.clip = None
    f.unlink()
    store.append(f, eps)
    page = _page(make_server(f.parent, port=0))
    assert "Nothing left to review" not in page
    assert f"{len(eps)} failures" in page and "no clips" in page


def test_review_takes_the_episodes_file_as_well_as_its_folder(tmp_path):
    # the report's "Not checked" line names the rows file; `relia review <file>` crashed
    from relia.cli import cmd_review

    f, _ = failures(tmp_path)
    srv = make_server(f, port=0)  # the file, not its folder
    assert "never touched the cube" in _page(srv)

    class Args:
        run, port, per_label = str(f), 0, 5

    import relia.core.review as review

    started = []

    class Stopped:  # serves until Ctrl-C, which comes at once
        server_address = ("127.0.0.1", 0)

        def serve_forever(self):
            raise KeyboardInterrupt

    def fake(run_dir, port, per_label):
        started.append(run_dir)
        return Stopped()

    orig, review.make_server = review.make_server, fake
    try:
        assert cmd_review(Args()) == 0
    finally:
        review.make_server = orig
    assert started == [f.parent]
