"""relia report --combine: one run's stress cells, stored as separate `relia pick` folders,
read as one run (one card, one stress curve, paired verdicts, clips from every folder)."""

import random

import pytest
from test_report import ep

from relia.cli import main
from relia.core import store
from relia.core.report import load_runs, markdown_card, write_report


def cell_dir(root, cell, run, axis="baseline", sev=0.0, p=0.9, n=100, seed=0, clip=None):
    rng = random.Random(f"{seed}-{run}-{cell}")
    eps = [ep(run, 1000 + i, axis, sev, rng.random() < p) for i in range(n)]
    if clip:  # the first failure carries a clip stored in this cell's own folder
        i = next(i for i, e in enumerate(eps) if not e.success)
        eps[i].clip = "clips/fail.mp4"
        (root / cell / run / "clips").mkdir(parents=True)
        (root / cell / run / "clips" / "fail.mp4").write_bytes(clip)
    f = root / cell / run / "episodes.jsonl"
    store.append(f, eps)
    return f


def stress_cells(root, run, drop=(0.88, 0.2), seed=0):
    return [
        cell_dir(root, "baseline", run, p=0.9, n=200, seed=seed),
        cell_dir(root, "shift05", run, "camera_shift", 0.5, drop[0], 60, seed),
        cell_dir(root, "shift1", run, "camera_shift", 1.0, drop[1], 60, seed),
    ]


def test_without_combine_each_cell_file_is_its_own_run(tmp_path):
    card = markdown_card(stress_cells(tmp_path, "act"))
    assert card.count("| act |") == 3  # today's behaviour, unchanged


def test_combine_makes_one_run_with_a_stress_curve_and_breaking_point(tmp_path):
    files = stress_cells(tmp_path, "act")
    card = markdown_card(files, combine=True)
    assert card.count("| act |") == 1
    assert "camera shift, from severity 1" in card
    page = write_report(files, tmp_path / "r.html", combine=True).read_text()
    assert page.count('<div class="card-head"><h3>act</h3>') == 1
    assert "no baseline rows" not in page


def test_combine_pairs_two_policies_across_their_cell_folders(tmp_path):
    files = stress_cells(tmp_path, "act", seed=1) + stress_cells(tmp_path, "aug", (0.9, 0.85), 2)
    runs, _ = load_runs(files, combine=True)
    assert len(runs) == 2
    card = markdown_card(files, combine=True)
    assert card.count("| act |") == 1 and card.count("| aug |") == 1
    assert "camera shift" in card.split("**Summary**")[1]  # a verdict on the stressed cell


def test_combine_embeds_clips_stored_in_another_cell_folder(tmp_path):
    import base64

    a = cell_dir(tmp_path, "baseline", "act", p=0.5, n=40)  # no clips in the first folder
    b = cell_dir(tmp_path, "shift1", "act", "camera_shift", 1.0, 0.1, 40, clip=b"shift-clip")
    page = write_report([a, b], tmp_path / "r.html", combine=True).read_text()
    assert base64.b64encode(b"shift-clip").decode() in page  # found in its own folder


def test_combine_refuses_rows_that_would_count_twice(tmp_path):
    a = cell_dir(tmp_path, "baseline", "act")
    b = cell_dir(tmp_path, "again", "act")  # the same cell and seeds in a second folder
    with pytest.raises(ValueError, match="twice"):
        load_runs([a, b], combine=True)


def test_report_combine_flag_and_a_hint_without_it(tmp_path, capsys):
    files = [str(f) for f in stress_cells(tmp_path, "act")]
    assert main(["report", *files, "--markdown"]) == 0
    assert "--combine" in capsys.readouterr().err  # says how to merge them
    assert main(["report", *files, "--markdown", "--combine"]) == 0
    assert capsys.readouterr().out.count("| act |") == 1


def test_the_same_file_twice_is_read_once_as_before(tmp_path):
    f = cell_dir(tmp_path, "baseline", "act")
    runs, _ = load_runs([f, f])
    assert len(runs) == 1 and len(runs[f]) == 100
