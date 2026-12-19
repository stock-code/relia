"""compare --json and gate --json (issue #189): the same verdicts and intervals as the text,
for coding agents and CI scripts, with the exit codes kept."""

import json

from relia.cli import main
from relia.core import store
from relia.core.taxonomy import classify


def ep(run, seed, ok, axis="baseline", sev=0.0):
    r = [0, 1, 2, 4] if ok else [0, 1, 1]
    t = "AlohaTransferCube-v0"
    return store.Episode(run, f"models/{run}", "aloha", t, seed, axis, sev, ok, len(r), r,
                         classify(t, r, ok))  # fmt: skip


def write(tmp_path, run, outcomes, axis="baseline", sev=0.0):
    f = tmp_path / run / "episodes.jsonl"
    store.append(f, [ep(run, 1000 + i, ok, axis, sev) for i, ok in enumerate(outcomes)])
    return str(f)


def run_json(capsys, argv):
    rc = main(argv)
    return rc, json.loads(capsys.readouterr().out)


def test_compare_json_matches_the_text_verdict(tmp_path, capsys):
    a = write(tmp_path, "a", [i % 2 == 0 for i in range(100)])  # 50/100
    b = write(tmp_path, "b", [i % 10 != 0 for i in range(100)])  # 90/100
    main(["compare", a, b])
    text = capsys.readouterr().out
    rc, d = run_json(capsys, ["compare", a, b, "--json"])
    assert rc == 0
    assert d["run_a"] == "a" and d["run_b"] == "b" and d["paired"] is True
    assert (d["n_a"], d["n_b"], d["k_a"], d["k_b"]) == (100, 100, 50, 90)
    assert d["rate_a"] == 0.5 and d["rate_b"] == 0.9
    assert d["ci_a"][0] < 0.5 < d["ci_a"][1]
    assert d["verdict"] == "B better" and abs(d["diff"] - 0.4) < 1e-9
    lo, hi = d["diff_ci"]
    assert f"+{round(lo * 100)} to +{round(hi * 100)} points" in text
    assert d["sentence"] in text and d["notices"] == []


def test_compare_json_says_a_missing_cell_with_exit_2(tmp_path, capsys):
    a = write(tmp_path, "a", [True] * 10)
    b = write(tmp_path, "b", [True] * 10)
    rc, d = run_json(capsys, ["compare", a, b, "--axis", "brightness", "--severity", "1", "--json"])
    assert rc == 2 and d["error"].startswith("a has no rows at brightness 1")


def test_gate_json_pass_and_fail_keep_their_exit_codes(tmp_path, capsys):
    good = write(tmp_path, "main", [i % 10 != 0 for i in range(200)])  # 90%
    same = write(tmp_path, "same", [i % 10 != 0 for i in range(200)])
    worse = write(tmp_path, "worse", [i % 2 == 0 for i in range(200)])  # 50%
    rc, d = run_json(capsys, ["gate", good, same, "--json"])
    assert rc == 0 and d["verdict"] == "pass" and d["exit_code"] == 0
    (cell,) = d["cells"]
    assert cell["cell"] == "baseline" and cell["verdict"] == "ok"
    assert (cell["n_main"], cell["n_candidate"]) == (200, 200)
    rc, d = run_json(capsys, ["gate", good, worse, "--json"])
    assert rc == 1 and d["verdict"] == "fail" and d["exit_code"] == 1
    assert d["cells"][0]["verdict"] == "regression" and d["cells"][0]["diff_ci"][1] < 0
    assert d["lines"][0].startswith("REGRESSION")


def test_gate_json_bad_input_is_an_error_with_exit_2(tmp_path, capsys):
    rc, d = run_json(capsys, ["gate", str(tmp_path / "nope"), str(tmp_path / "x"), "--json"])
    assert rc == 2 and d["verdict"] == "error" and d["exit_code"] == 2 and d["error"]


def test_made_up_rows_are_flagged_in_json(tmp_path, capsys):
    from relia.core.demo import NOTICE, write_demo

    a, b = write_demo(tmp_path / "demo")
    _, d = run_json(capsys, ["compare", str(a), str(b), "--json"])
    assert NOTICE in d["notices"]
    _, d = run_json(capsys, ["gate", str(a), str(b), "--json"])
    assert NOTICE in d["notices"]


def test_compare_json_on_a_missing_file_is_a_json_error(tmp_path, capsys):
    b = write(tmp_path, "b", [True] * 10)
    rc, d = run_json(capsys, ["compare", str(tmp_path / "nope.jsonl"), b, "--json"])
    assert rc == 2 and d["verdict"] == "error" and "nope.jsonl" in d["error"]


def test_gate_with_no_shared_cell_is_bad_input_not_a_regression(tmp_path, capsys):
    a = write(tmp_path, "a", [True] * 10)
    b = write(tmp_path, "b", [True] * 10, axis="brightness", sev=1.0)
    assert main(["gate", a, b]) == 2
    capsys.readouterr()
    rc, d = run_json(capsys, ["gate", a, b, "--json"])
    assert rc == 2 and d["verdict"] == "error" and "no shared cells" in d["error"]


def test_compare_json_gives_the_sim_to_real_split(tmp_path, capsys):
    sim = write(tmp_path, "sim", [True, True, False, False])
    real = write(tmp_path, "real", [True, False, True, False])
    for run, env in (("sim", "sim"), ("real", "real")):
        rows = store.read(tmp_path / run / "episodes.jsonl")
        for e in rows:
            e.env = env
        store.write(tmp_path / run / "episodes.jsonl", rows)
    _, d = run_json(capsys, ["compare", sim, real, "--json"])
    assert d["sim_to_real"] == {"placements": 4, "sim": 2, "arm": 2, "both": 1,
                                "only_sim": 1, "only_arm": 1}  # fmt: skip
