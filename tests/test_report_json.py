"""Tester: `relia report --json`, one machine-readable bundle rebuilt from the rows: per-run rates
with intervals, stress breaking points, failure labels, person-checked label accuracy (without
reviews the rules were changed to match), head-to-head verdicts, input hashes and what the report
does not show. Same rows, same bytes."""

import hashlib
import json

import pytest
from test_report import ep, make_run

from relia.cli import main
from relia.core import store
from relia.core.report import report_data


def _two(tmp_path):
    fa, _ = make_run(tmp_path, "act", 0.8, [("lighting", 1.0, 0.2)], n=120, n_stress=40, seed=1)
    fb, _ = make_run(tmp_path, "act_v2", 0.95, [("lighting", 1.0, 0.9)], n=120, n_stress=40, seed=2)
    return fa, fb


def test_bundle_has_rates_breaks_labels_and_comparisons(tmp_path):
    fa, fb = _two(tmp_path)
    d = report_data([fa, fb], published={"act": 0.9})
    assert d["schema_version"] == 1 and d["relia_version"]
    a = next(r for r in d["runs"] if r["run"] == "act")
    base = a["baseline"]
    assert base["n"] == 120 and 0 <= base["ci_95"][0] < base["rate"] < base["ci_95"][1] <= 1
    assert a["published"] == {"rate": 0.9, "inside_ci": base["ci_95"][0] <= 0.9 <= base["ci_95"][1]}
    light = a["stress"]["lighting"]
    assert light["breaking_point"] == 1.0 and light["curve"][0]["n"] == 40
    assert sum(a["failures"]["baseline"].values()) == base["n"] - base["k"]
    assert a["failures"]["label_source"]
    (c,) = d["comparisons"]
    assert (c["run_a"], c["run_b"], c["paired"]) == ("act", "act_v2", True)
    cell = c["cells"][0]
    assert cell["axis"] == "baseline" and cell["verdict"] in {"B better", "can't tell yet"}
    assert set(cell) >= {"diff", "diff_ci", "p_value", "more_trials", "sequential"}
    assert "setup_differs" in c
    assert any("training-seed" in x for x in d["not_checked"])


def test_same_rows_give_the_same_bytes_and_hash_the_inputs(tmp_path):
    fa, fb = _two(tmp_path)
    one = json.dumps(report_data([fa, fb]), sort_keys=True)
    assert one == json.dumps(report_data([fa, fb]), sort_keys=True)
    inp = report_data([fa, fb])["inputs"]
    assert inp[0]["path"] == str(fa) and inp[0]["run"] == "act" and inp[0]["episode_count"] == 160
    assert inp[0]["sha256"] == hashlib.sha256(fa.read_bytes()).hexdigest()
    folder = report_data([fa.parent])["inputs"][0]  # a run folder hashes its rows file
    assert folder["sha256"] == inp[0]["sha256"]


def test_review_accuracy_leaves_out_reviews_the_rules_were_fitted_to(tmp_path):
    f = tmp_path / "r" / "episodes.jsonl"
    eps = [ep("r", i, ok=False) for i in range(6)]
    store.append(f, eps)
    lab = eps[0].label_text
    rows = [{"axis": "baseline", "severity": 0.0, "seed": i, "rule_label": lab,
             "verdict": "confirm"} for i in range(4)]  # fmt: skip
    # a correction the rules now agree with: it helped fit them, so it can't score them
    rows.append({"axis": "baseline", "severity": 0.0, "seed": 4, "rule_label": "old",
                 "verdict": "correct", "label": lab})  # fmt: skip
    (f.parent / "reviews.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rev = report_data([f])["runs"][0]["reviews"]
    assert rev["reviewed"] == 4 and rev["agreed"] == 4 and rev["left_out_fitted"] == 1
    assert rev["accuracy"] == 1.0 and rev["ci_95"][1] == 1.0


def test_no_reviews_says_none(tmp_path):
    fa, _ = _two(tmp_path)
    assert report_data([fa])["runs"][0]["reviews"] is None


def test_combine_reads_cells_from_several_files_as_one_run(tmp_path):
    base = tmp_path / "base" / "episodes.jsonl"
    stress = tmp_path / "light" / "episodes.jsonl"
    store.append(base, [ep("p", 1000 + i) for i in range(30)])
    store.append(stress, [ep("p", 1000 + i, "lighting", 1.0, ok=i % 2 == 0) for i in range(30)])
    d = report_data([base, stress], combine=True)
    assert len(d["runs"]) == 1 and d["runs"][0]["episodes"] == 60 and len(d["inputs"]) == 2
    assert d["comparisons"] == []


def test_cli_prints_json_writes_out_and_refuses_bad_input(tmp_path, capsys):
    fa, fb = _two(tmp_path)
    assert main(["report", str(fa), str(fb), "--json", "--published", "act=0.9"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["runs"][0]["published"]["rate"] == 0.9
    out = tmp_path / "bundle.json"
    assert main(["report", str(fa), "--json", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["schema_version"] == 1
    capsys.readouterr()
    assert main(["report", str(fa), "--json", "--markdown"]) == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "error"
    assert main(["report", str(tmp_path / "missing.jsonl"), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "error"
    assert main(["report", str(fa), "--json", "--published", "act=2"]) == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "error"


@pytest.mark.parametrize("synthetic", [True])
def test_made_up_rows_carry_their_notice(tmp_path, synthetic):
    from relia.core.demo import write_demo

    a, b = write_demo(tmp_path / "demo")
    d = report_data([a, b])
    assert d["notices"] and d["synthetic"] is synthetic


def test_review_files_are_hashed_too(tmp_path):
    f = tmp_path / "r" / "episodes.jsonl"
    store.append(f, [ep("r", i, ok=False) for i in range(3)])
    assert report_data([f])["reviews_files"] == []
    rv = f.parent / "reviews.jsonl"
    rv.write_text(json.dumps({"axis": "baseline", "severity": 0.0, "seed": 0,
                              "rule_label": "x", "verdict": "confirm"}) + "\n")  # fmt: skip
    (got,) = report_data([f])["reviews_files"]
    assert got == {"path": str(rv), "sha256": hashlib.sha256(rv.read_bytes()).hexdigest()}
