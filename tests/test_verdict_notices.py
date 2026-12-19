"""Made-up rows (a `--robot fake` rehearsal, `relia demo`) must say so in every verdict a person
might paste somewhere: gate, rank and the text summary, not only the report and compare."""

from relia.core.demo import FAKE_NOTICE, NOTICE


def _fake_session(tmp_path):
    from relia.cli import main

    out = tmp_path / "cube"
    assert main(["race-real", "--a", "ckpt/old", "--b", "ckpt/new", "--name-a", "old",
                 "--name-b", "new", "--task", "cube", "--out", str(out), "--robot", "fake",
                 "--fake", "0.6,0.5", "--seed", "1", "--max", "8"]) == 0  # fmt: skip
    return [out / "old" / "episodes.jsonl", out / "new" / "episodes.jsonl"]


def test_gate_says_fake_robot_rows_are_made_up_before_its_verdict(tmp_path, capsys):
    from relia.cli import main

    a, b = _fake_session(tmp_path)
    capsys.readouterr()
    main(["gate", str(a), str(b)])
    said = capsys.readouterr().out
    assert FAKE_NOTICE in said and said.index(FAKE_NOTICE) < said.index("PASS" if "PASS" in said
                                                                         else "FAIL")  # fmt: skip


def test_rank_says_fake_robot_rows_are_made_up_before_its_table(tmp_path, capsys):
    from relia.cli import main

    a, b = _fake_session(tmp_path)
    capsys.readouterr()
    assert main(["rank", str(a), str(b)]) == 0
    said = capsys.readouterr().out
    assert FAKE_NOTICE in said and said.index(FAKE_NOTICE) < said.index("rank ")


def test_the_text_summary_carries_the_notice_and_demo_says_it_once(tmp_path, capsys):
    from relia.cli import main
    from relia.core.report import summary_text

    assert FAKE_NOTICE in summary_text(_fake_session(tmp_path))
    capsys.readouterr()
    assert main(["demo", "--out", str(tmp_path / "demo")]) == 0
    assert capsys.readouterr().out.count(NOTICE) == 1


def test_real_rows_get_no_notice(tmp_path, capsys):
    from relia.cli import main
    from relia.core import store
    from relia.core.report import summary_text

    files = _fake_session(tmp_path)
    for f in files:  # the same rows, as if a real arm had made them
        rows = store.read(f)
        for e in rows:
            e.setup = {**e.setup, "robot": "so101"}
        f.unlink()
        store.append(f, rows)
    capsys.readouterr()
    main(["gate", *map(str, files)])
    main(["rank", *map(str, files)])
    said = capsys.readouterr().out + summary_text(files)
    assert FAKE_NOTICE not in said and NOTICE not in said
