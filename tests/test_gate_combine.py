"""relia gate across a run's stress cells stored as separate `relia pick` folders: each side's
files become one run, so one family-wise pass covers every shared cell (issue #135)."""

from test_report_combine import cell_dir, stress_cells

from relia.cli import main


def test_gate_reads_each_sides_cell_files_as_one_run(tmp_path, capsys):
    a = stress_cells(tmp_path / "a", "act")
    b = stress_cells(tmp_path / "b", "act_v2", drop=(0.88, 0.2))
    rc = main(["gate", "--main", *map(str, a), "--candidate", *map(str, b)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "3 cells" in out


def test_gate_fails_on_a_regression_in_one_stress_cell(tmp_path, capsys):
    a = stress_cells(tmp_path / "a", "act", drop=(0.88, 0.85))
    b = stress_cells(tmp_path / "b", "act_v2", drop=(0.88, 0.1))
    rc = main(["gate", "--main", *map(str, a), "--candidate", *map(str, b)])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert out.startswith("FAIL") and "3 cells" in out


def test_gate_refuses_a_cell_held_by_two_files_on_one_side(tmp_path, capsys):
    a = stress_cells(tmp_path / "a", "act")
    again = cell_dir(tmp_path / "a", "baseline_again", "act", p=0.9, n=200)
    b = stress_cells(tmp_path / "b", "act_v2")
    rc = main(["gate", "--main", *map(str, a), str(again), "--candidate", *map(str, b)])
    assert rc == 2
    assert "count those episodes twice" in capsys.readouterr().err


def test_gate_refuses_two_runs_on_one_side(tmp_path, capsys):
    a = stress_cells(tmp_path / "a", "act")
    other = cell_dir(tmp_path / "a", "tilt", "diffusion", "camera_tilt", 0.5, 0.8, 60)
    b = stress_cells(tmp_path / "b", "act_v2")
    rc = main(["gate", "--main", *map(str, a), str(other), "--candidate", *map(str, b)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "act" in err and "diffusion" in err


def test_gate_with_two_paths_is_unchanged(tmp_path, capsys):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    b = cell_dir(tmp_path / "b", "baseline", "act_v2", n=200)
    assert main(["gate", str(a), str(b)]) == 0
    assert "1 cells" in capsys.readouterr().out


def test_gate_refuses_paths_both_ways_at_once(tmp_path, capsys):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    b = cell_dir(tmp_path / "b", "baseline", "act_v2", n=200)
    assert main(["gate", str(a), str(b), "--main", str(a), "--candidate", str(b)]) == 2
    assert "either" in capsys.readouterr().err


def test_gate_says_a_missing_path_is_missing_not_a_regression(tmp_path, capsys):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    assert main(["gate", str(a), str(tmp_path / "typo.jsonl")]) == 2
    assert "typo.jsonl" in capsys.readouterr().err
    assert main(["gate", "--main", str(a), "--candidate", str(tmp_path / "b/*/act")]) == 2
    assert "b/*/act" in capsys.readouterr().err


def test_gate_says_a_folder_without_rows_has_no_rows(tmp_path, capsys):
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    (tmp_path / "artifact").mkdir()  # downloaded, but the job that wrote it failed
    assert main(["gate", str(a), str(tmp_path / "artifact")]) == 2
    assert "artifact" in capsys.readouterr().err


def test_gate_turns_an_unexpected_crash_into_exit_2_not_a_regression(tmp_path, capsys, monkeypatch):
    import relia.core.gate

    def boom(*a, **k):
        raise PermissionError("rows unreadable")

    monkeypatch.setattr(relia.core.gate, "gate", boom)
    a = cell_dir(tmp_path / "a", "baseline", "act", n=200)
    b = cell_dir(tmp_path / "b", "baseline", "act_v2", n=200)
    assert main(["gate", str(a), str(b)]) == 2
    assert "rows unreadable" in capsys.readouterr().err
