"""Tester: check-demos --stats-only takes several datasets (a training mixture) and prints one
summary for all of them, plain, --markdown or --json. Exit 2 if any input can't be read (never
hidden as clean), 1 if any dataset has a trap, 0 if all are clean. One dataset is unchanged."""

import json

import pytest
from test_dataset_stats_formats import _groot_stats, _openpi, _write_groot, _write_openpi
from test_demos_stats import _meta, _stat, _write

from relia.cli import main


def _lerobot(tmp_path, trap=False):
    info, stats = _meta()
    if trap:
        stats["observation.state"] = _stat([10.0, 0.0, 10.0, 10.0, 10.0, 10.0])
    return _write(tmp_path / ("trap" if trap else "clean"), info, stats)


def _mix(tmp_path, trap=False):
    """A LeRobot folder, an OpenPI norm_stats.json and a GR00T folder; the LeRobot one has a
    near-zero state std when trap is set."""
    return [_lerobot(tmp_path, trap), _write_openpi(tmp_path, _openpi()),
            _write_groot(tmp_path, _groot_stats())]  # fmt: skip


def _json(capsys, *roots):
    code = main(["check-demos", *roots, "--stats-only", "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_all_clean_exits_0_in_every_output(tmp_path, capsys):
    roots = _mix(tmp_path)
    code, got = _json(capsys, *roots)
    assert code == 0 and got["exit_code"] == 0 and got["verdict"] == "ok"
    assert [d["dataset"] for d in got["datasets"]] == roots
    assert [d["format"] for d in got["datasets"]] == ["lerobot", "openpi", "groot"]
    assert [d["verdict"] for d in got["datasets"]] == ["ok"] * 3
    assert got["findings_total"] == 0
    assert main(["check-demos", *roots, "--stats-only"]) == 0
    out = capsys.readouterr().out
    assert all(r in out for r in roots) and "3 datasets" in out and "not loaded" in out
    assert main(["check-demos", *roots, "--stats-only", "--markdown"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("### relia check-demos: PASS")
    assert "| Dataset | Format | Status | Findings |" in md
    assert md.count("| ok | 0 |") == 3


def test_one_trap_exits_1_and_names_its_dataset(tmp_path, capsys):
    roots = _mix(tmp_path, trap=True)
    code, got = _json(capsys, *roots)
    assert code == 1 and got["verdict"] == "traps" and got["findings_total"] >= 1
    first, *rest = got["datasets"]
    assert first["verdict"] == "traps" and first["findings"]
    assert all(d["verdict"] == "ok" and d["findings"] == [] for d in rest)
    assert main(["check-demos", *roots, "--stats-only"]) == 1
    out = capsys.readouterr().out
    assert roots[0] in out and "- " in out
    assert main(["check-demos", *roots, "--stats-only", "--markdown"]) == 1
    md = capsys.readouterr().out
    assert "FAIL" in md and "| traps |" in md and f"#### {roots[0]}" in md


@pytest.mark.parametrize("extra", [[], ["--json"], ["--markdown"]])
def test_one_unreadable_input_exits_2_never_clean(tmp_path, capsys, extra):
    roots = [*_mix(tmp_path), str(tmp_path / "missing")]
    code = main(["check-demos", *roots, "--stats-only", *extra])
    out, err = capsys.readouterr()
    assert code == 2
    if extra == ["--json"]:
        got = json.loads(out)
        assert got["verdict"] == "error" and "missing" in got["error"]
    else:
        assert out == "" and err.startswith("relia: ") and "missing" in err


def test_several_datasets_need_stats_only(tmp_path, capsys):
    roots = _mix(tmp_path)
    assert main(["check-demos", *roots]) == 2
    assert "--stats-only" in capsys.readouterr().err
    assert main(["check-demos", *roots[:2], "--stats-only", "--compare", roots[2]]) == 2
    assert "--compare" in capsys.readouterr().err


def test_one_dataset_output_is_unchanged(tmp_path, capsys):
    root = _lerobot(tmp_path)
    code, got = _json(capsys, root)
    assert code == 0 and set(got) == {"dataset", "format", "verdict", "exit_code", "findings"}
