"""relia demo (synthetic rows, no GPU) and the paste-ready Markdown reliability card."""

import subprocess
import sys

from test_report import make_run

from relia.cli import main
from relia.core import store


def test_demo_writes_rows_and_a_report_marked_synthetic(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path / "d")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Synthetic demo data")
    for name in ("current", "candidate"):
        rows = store.read(tmp_path / "d" / name / "episodes.jsonl")
        assert rows and all(e.setup["source"] == "synthetic-demo" for e in rows)
    page = (tmp_path / "d" / "report.html").read_text()
    assert "Synthetic demo data, not a real policy" in page
    assert "simulated episodes" not in page  # not passed off as simulation either
    assert "PASS" in out or "FAIL" in out  # the gate verdict
    # the gate's intervals are family-wise across its 5 cells, so wider than the summary's
    # single comparison: the header says so, as `relia gate` does
    assert "PASS: candidate vs current, 5 cells, family-wise 95%" in out
    assert "wider than one comparison alone" in out
    assert "relia compare" in out  # what to run next


def test_demo_is_deterministic(tmp_path):
    main(["demo", "--out", str(tmp_path / "x")])
    main(["demo", "--out", str(tmp_path / "y")])
    for name in ("current", "candidate"):
        a = (tmp_path / "x" / name / "episodes.jsonl").read_text()
        b = (tmp_path / "y" / name / "episodes.jsonl").read_text()
        assert a == b


def test_demo_needs_no_torch_or_simulator(tmp_path):
    code = (
        "import sys; from relia.cli import main; main(['demo', '--out', sys.argv[1]]);"
        "bad = [m for m in ('torch', 'mujoco', 'lerobot', 'gymnasium') if m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    )
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "d")], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()[-500:]


def test_demo_refuses_to_overwrite_rows(tmp_path):
    main(["demo", "--out", str(tmp_path / "d")])
    assert main(["demo", "--out", str(tmp_path / "d")]) == 2


def test_markdown_card_has_rates_intervals_breaks_and_the_verdict(tmp_path):
    from relia.core.report import markdown_card

    fa, a = make_run(tmp_path, "act", 0.7, [("brightness", 0.5, 0.5), ("brightness", 1.0, 0.2)])
    fb, _ = make_run(tmp_path, "act_v2", 0.9, [("brightness", 1.0, 0.5)], seed=1)
    card = markdown_card([fa, fb], published={"act": 0.83})
    k = sum(e.success for e in a if e.axis == "baseline")
    assert f"{k}/200" in card and "95%" in card
    assert "| act |" in card and "| act_v2 |" in card
    assert "brightness" in card and "from severity" in card
    assert "83%" in card  # the model card's claim, next to ours
    assert "act_v2 is better than act" in card
    assert "Not checked" in card
    assert "<" not in card.replace("<br>", "")  # Markdown, no HTML tags


def test_report_markdown_prints_or_writes_and_html_is_unchanged(tmp_path, capsys):
    fa, _ = make_run(tmp_path, "act", 0.7, [])
    assert main(["report", str(fa), "--markdown"]) == 0
    assert "| act |" in capsys.readouterr().out
    assert main(["report", str(fa), "--markdown", "--out", str(tmp_path / "card.md")]) == 0
    assert "| act |" in (tmp_path / "card.md").read_text()
    assert main(["report", str(fa), "--out", str(tmp_path / "r.html")]) == 0
    assert (tmp_path / "r.html").read_text().startswith("<!doctype html>")


def test_report_without_out_or_markdown_is_refused(tmp_path):
    fa, _ = make_run(tmp_path, "act", 0.7, [])
    assert main(["report", str(fa)]) == 2


def test_markdown_card_without_baseline_rows_says_so(tmp_path):
    from test_report import ep

    from relia.core.report import markdown_card

    f = tmp_path / "x" / "episodes.jsonl"
    store.append(f, [ep("x|y", i, "brightness", 1.0, ok=i % 2 == 0) for i in range(20)])
    card = markdown_card([f], published={"x|y": 0.8})
    row = next(line for line in card.splitlines() if line.startswith("| x"))
    assert "80%" in row and "inside" not in row  # no interval to be inside of
    assert "0/0" not in row and "no baseline rows" in row
    assert "no clear drop" not in row
    assert "x\\|y" in row and row.count(" | ") == 6  # the pipe in the name is escaped


def test_write_demo_twice_replaces_rows_instead_of_doubling(tmp_path):
    from relia.core.demo import write_demo

    write_demo(tmp_path)
    a, _ = write_demo(tmp_path)
    assert sum(e.axis == "baseline" for e in store.read(a)) == 200


def test_markdown_card_names_unlabelled_failures(tmp_path):
    from relia.core.report import markdown_card

    f = tmp_path / "r" / "episodes.jsonl"
    rows = [store.Episode("r", "p", "lerobot-eval", "libero", i, "baseline", 0.0, i < 8, 10,
                          [0.0], None if i >= 8 else "success") for i in range(20)]  # fmt: skip
    store.append(f, rows)
    card = markdown_card([f])
    assert "unlabelled (12 of 12)" in card
    assert "None (" not in card
