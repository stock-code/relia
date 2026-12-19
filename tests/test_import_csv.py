"""relia import <file>.csv: a per-episode table becomes rows that compare, gate and report read."""

import json

import pytest

from relia.cli import main
from relia.core import store
from relia.core.importer import import_csv


def write(path, header, rows):
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_csv_rows_with_defaults_and_optional_columns(tmp_path):
    f = write(tmp_path / "a.csv", "﻿Seed,Task,Success,axis,severity,label,steps",
              ["1,pick,yes,baseline,0,,120", "2,pick,no,brightness,0.5,dropped,300",
               "3,place,TRUE,baseline,0,,90"])  # fmt: skip
    eps = import_csv(f, "a")
    got = [(e.seed, e.task, e.success) for e in eps]
    assert got == [(1, "pick", True), (2, "pick", False), (3, "place", True)]
    assert eps[1].cell == ("brightness", 0.5) and eps[1].label == "dropped" and eps[1].steps == 300
    assert eps[0].label is None and eps[0].policy == "a" and eps[0].env == "csv"
    assert eps[0].setup == {"source": "csv"}
    bare = import_csv(write(tmp_path / "b.csv", "success", ["1", "0"]), "b", default_task="t")
    got = [(e.seed, e.task, e.axis, e.severity) for e in bare]
    assert got == [(0, "t", "baseline", 0.0), (1, "t", "baseline", 0.0)]
    ep = import_csv(write(tmp_path / "c.csv", "episode,success", ["7,0"]), "c")
    assert ep[0].seed == 7 and ep[0].label is None  # no label column: unlabelled, as rows


@pytest.mark.parametrize(
    ("header", "rows", "says"),
    [
        ("seed,ok", ["1,1"], "success"),
        ("seed,success", [], "no rows"),
        ("seed,success", ["1,maybe"], "row 2"),
        ("seed,success", ["x,1"], "seed"),
        ("seed,success,severity", ["1,1,high"], "severity"),
        ("seed,success,severity", ["1,1,nan"], "severity"),
        ("seed,task,success", ["1,pick,1", "2,pick,0", "1,pick,0"], "rows 2 and 4"),
        ("Seed,seed,success", ["1,2,1"], "seed"),
        ("seed,success,steps", ["1,1,-5"], "steps"),
        ("seed,success,label", ["1,0," + "x" * 200_000], "row 2"),  # csv's field size limit
    ],
)
def test_bad_csv_is_refused_with_the_row_or_column(tmp_path, header, rows, says):
    with pytest.raises(ValueError, match=says):
        import_csv(write(tmp_path / "bad.csv", header, rows), "x")


def paired(tmp_path, name, ok):
    rows = [f"{i},pick,{int(ok(i))}" for i in range(60)]
    return write(tmp_path / f"{name}.csv", "seed,task,success", rows)


def test_import_flows_into_compare_gate_drift_and_report(tmp_path, capsys):
    a = paired(tmp_path, "a", lambda i: i % 2 == 0)  # 30/60
    b = paired(tmp_path, "b", lambda i: i % 10 != 0)  # 54/60
    for name, f in (("a", a), ("b", b)):
        assert main(["import", str(f), "--name", name, "--out", str(tmp_path / name)]) == 0
    assert "Imported 60 episodes" in capsys.readouterr().out
    ra, rb = str(tmp_path / "a"), str(tmp_path / "b")
    assert main(["compare", ra, rb, "--json"]) == 0
    v = json.loads(capsys.readouterr().out)
    assert v["paired"] and v["k_a"] == 30 and v["k_b"] == 54 and v["verdict"] == "B better"
    assert main(["gate", rb, ra, "--json"]) == 1  # a is a clear regression from b
    capsys.readouterr()
    assert main(["drift", ra, "--baseline", rb]) == 1
    capsys.readouterr()
    assert main(["report", ra, rb, "--out", str(tmp_path / "r.html")]) == 0
    assert "n=60" in (tmp_path / "r.html").read_text()


def test_cli_bad_csv_and_repeats_exit_2(tmp_path, capsys):
    bad = write(tmp_path / "bad.csv", "seed,ok", ["1,1"])
    assert main(["import", str(bad), "--name", "x", "--out", str(tmp_path / "x")]) == 2
    assert "success" in capsys.readouterr().out
    a = paired(tmp_path, "a", lambda i: True)
    out = str(tmp_path / "a")
    assert main(["import", str(a), "--name", "a", "--out", out]) == 0
    assert main(["import", str(a), "--name", "a", "--out", out, "--append"]) == 2
    assert "already in" in capsys.readouterr().out
    assert len(store.read(tmp_path / "a")) == 60


def _cells(tmp_path, name, axis, sev, ok):
    rows = [f"{s},{int(ok(s))},{axis},{sev}" for s in range(40)]
    return write(tmp_path / f"{name}_{axis}.csv", "seed,success,axis,severity", rows)


@pytest.mark.parametrize("as_json", [False, True])
def test_compare_takes_a_custom_axis_it_suggests(tmp_path, capsys, as_json):
    for name, ok in (("a", lambda s: s % 2 == 0), ("b", lambda s: s % 4 != 3)):
        csv = _cells(tmp_path, name, "lighting", 0.5, ok)
        assert main(["import", str(csv), "--name", name, "--out", str(tmp_path / name)]) == 0
    capsys.readouterr()
    argv = ["compare", str(tmp_path / "a"), str(tmp_path / "b"), "--axis", "lighting",
            "--severity", "0.5"] + (["--json"] if as_json else [])  # fmt: skip
    assert main(argv) == 0
    out = capsys.readouterr().out
    if as_json:
        assert json.loads(out)["verdict"] != "error"
    else:
        assert "Paired on the 40 seeds" in out


def test_compare_still_orders_built_in_axes(tmp_path, capsys):
    from relia.cli import _compare_axis

    assert _compare_axis("camera_shift+brightness") == _compare_axis("brightness+camera_shift")
    assert _compare_axis(" lighting ") == "lighting"


def test_append_another_cell_on_the_same_seeds(tmp_path, capsys):
    out = str(tmp_path / "a")
    base = _cells(tmp_path, "a", "baseline", 0, lambda s: True)
    stress = _cells(tmp_path, "a", "brightness", 0.5, lambda s: s % 2 == 0)
    assert main(["import", str(base), "--name", "a", "--out", out]) == 0
    assert main(["import", str(stress), "--name", "a", "--out", out, "--append"]) == 0
    assert len(store.read(tmp_path / "a")) == 80
    assert main(["import", str(stress), "--name", "a", "--out", out, "--append"]) == 2
    assert "already in" in capsys.readouterr().out
    assert len(store.read(tmp_path / "a")) == 80
