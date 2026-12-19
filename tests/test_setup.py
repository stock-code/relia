"""Tester: rows say what produced them, and comparisons flag a changed setup.

Found overnight 2026-11-15: SmolVLA rows made a day earlier did not reproduce on current code
(32 of 50 reward traces split after step 100) while today's code repeats itself exactly. The
rows had no record of what made them, so nobody could tell the policy from the setup."""

import sys

from test_report import ep, make_run

from relia.cli import main
from relia.core import setup, store


def test_collect_records_versions_device_and_batch_without_importing_torch():
    had_torch = "torch" in sys.modules
    s = setup.collect("mps", 10)
    assert s["device"] == "mps" and s["batch"] == 10
    assert {"relia", "lerobot", "torch", "mujoco", "python", "machine"} <= set(s)
    assert ("torch" in sys.modules) == had_torch


def _with(eps, **kw):
    for e in eps:
        e.setup = {"relia": "abc1234", "torch": "2.8.0", "device": "mps", "batch": 10} | kw
    return eps


def test_differences_names_each_changed_field():
    a = _with([ep("a", 1)])
    b = _with([ep("b", 1)], torch="2.9.0", relia="def5678")
    assert setup.differences(a, b) == ["relia abc1234 vs def5678", "torch 2.8.0 vs 2.9.0"]
    assert setup.differences(a, _with([ep("c", 1)])) == []


def test_differences_says_when_a_run_did_not_record_its_setup():
    a = _with([ep("a", 1)])
    assert setup.differences(a, [ep("old", 1)]) == ["setup not recorded for old"]


def test_mixed_setups_inside_one_run_are_flagged():
    a = _with([ep("a", 1)]) + _with([ep("a", 2)], torch="2.9.0")
    assert setup.differences(a, a) == ["a mixes setups: torch 2.8.0, 2.9.0"]


def test_rows_round_trip_the_setup(tmp_path):
    f = tmp_path / "r.jsonl"
    store.append(f, _with([ep("a", 1)]))
    assert store.read(f)[0].setup["torch"] == "2.8.0"


def test_compare_prints_setup_differences(tmp_path, capsys):
    fa, a = make_run(tmp_path, "act", 0.6, [])
    fb, b = make_run(tmp_path, "act_replan50", 0.95, [], seed=1)
    store.write(fa, _with(a))
    store.write(fb, _with(b, torch="2.9.0"))
    assert main(["compare", str(fa), str(fb)]) == 0
    assert "Setup differs: torch 2.8.0 vs 2.9.0" in capsys.readouterr().out


def test_report_notes_a_setup_difference_under_the_comparison(tmp_path):
    from relia.core.report import write_report

    fa, a = make_run(tmp_path, "act", 0.6, [])
    fb, b = make_run(tmp_path, "act_replan50", 0.95, [], seed=1)
    store.write(fa, _with(a))
    store.write(fb, _with(b, device="cpu"))
    html = write_report([fa, fb], tmp_path / "r.html").read_text()
    assert "Setup differs" in html and "device mps vs cpu" in html


def test_uncommitted_relia_code_is_marked_dirty(tmp_path, monkeypatch):
    # Found on the first real race: rows made from uncommitted code read as a clean commit,
    # because the dirty check looked for a "src" folder inside the package folder.
    import subprocess

    repo = tmp_path / "repo"
    pkg = repo / "src" / "relia"
    (pkg / "core").mkdir(parents=True)
    (pkg / "core" / "setup.py").write_text("x = 1\n")
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "c"], check=True)
    monkeypatch.setattr(setup, "__file__", str(pkg / "core" / "setup.py"))
    assert not setup._relia_code().endswith("+dirty")
    (pkg / "cli.py").write_text("x = 2\n")  # a change outside core/ counts too
    assert setup._relia_code().endswith("+dirty")


def test_instruction_is_recorded_but_not_a_setup_difference():
    a = _with([ep("act", 1)], instruction=None)
    b = _with([ep("vla", 1)], instruction="Pick up the cube")
    assert setup.collect("mps", 10, "Pick up the cube")["instruction"] == "Pick up the cube"
    assert setup.differences(a, b) == []


def test_changed_since_names_fields_that_moved():
    rows = _with([ep("a", 1)])
    now = {"relia": "abc1234", "torch": "2.9.0", "device": "mps", "batch": 10}
    assert setup.changed_since(rows, now) == ["torch 2.8.0 then, 2.9.0 now"]
    assert setup.changed_since([ep("old", 1)], now) == ["the rows did not record their setup"]


def test_report_moves_unrecorded_setups_to_the_limits_section(tmp_path):
    # Overnight 2026-11-16 the comparison note said "setup not recorded" for every pair, since
    # most stored rows predate setup records: true, but noise above the verdicts. It belongs
    # with the report's other limits, once, with a count.
    from relia.core.report import write_report

    fa, _ = make_run(tmp_path, "act", 0.6, [])
    fb, _ = make_run(tmp_path, "act_replan50", 0.95, [], seed=1)
    html = write_report([fa, fb], tmp_path / "r.html").read_text()
    assert "Setup differs" not in html
    assert "400 of 400 rows predate setup records" in html


class _Backend:
    def __init__(self, ok):
        self.ok = ok

    def is_available(self):
        return self.ok


class _FakeTorch:
    def __init__(self, cuda, mps):
        self.cuda = _Backend(cuda)
        self.backends = type("B", (), {"mps": _Backend(mps)})()


def test_auto_device_picks_what_the_machine_has(monkeypatch):
    """Found on Linux 2026-11-16: the default device was "mps", so every run on a Linux box
    (a user's CI) failed at load with "PyTorch is not linked with support for mps"."""
    for cuda, mps, want in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
        monkeypatch.setitem(sys.modules, "torch", _FakeTorch(cuda, mps))
        assert setup.pick_device("auto") == want
    assert setup.pick_device("cpu") == "cpu"  # an explicit choice is kept


def test_the_demos_an_envelope_was_measured_against_are_not_setup():
    # --demos only measures commands against the training range; it never changes a run
    demos = {"envelope_demos": {"a": "demos/a", "b": "demos/b"}}
    stored = _with([ep("a", 1)], **demos)
    now = dict(stored[0].setup)
    del now["envelope_demos"]
    assert setup.changed_since(stored, now) == []
    assert setup.differences(stored, _with([ep("b", 1)])) == []
    resumed = _with([ep("a", 1)]) + stored  # a session resumed with --demos added
    assert setup.differences(resumed, resumed) == []
