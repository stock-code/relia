"""Tester: check-eval --markdown prints a paste-ready card (PR, issue) drawn from its --json
report, with the same exit codes (traps exit 0, 1 with --strict, bad input 2 as a plain error);
import --help names every format import reads."""

import json

from test_json_more import _cfg

from relia.cli import main
from relia.core.cards import eval_card


def _card(capsys, *argv):
    code = main(["check-eval", *argv, "--markdown"])
    out, err = capsys.readouterr()
    return code, out, err


def test_traps_card_exits_0_and_1_with_strict(tmp_path, capsys):
    cmd = _cfg(tmp_path)
    code, out, _ = _card(capsys, cmd)
    assert code == 0 and out.startswith("### relia check-eval: ")
    assert "| Policy |" in out and "ckpt" in out and "| Env | libero |" in out
    assert "lerobot #5185" in out and "https://github.com/huggingface/lerobot/issues/5185" in out
    main(["check-eval", cmd, "--json"])
    n = len(json.loads(capsys.readouterr().out)["warnings"])
    assert out.count("\n- ") >= n
    code, strict, _ = _card(capsys, cmd, "--strict")
    assert code == 1 and "FAIL" in strict.splitlines()[0]


def test_clean_card_exits_0(tmp_path, capsys):
    cfg = tmp_path / "act"
    cfg.mkdir()
    (cfg / "config.json").write_text(json.dumps({"type": "act"}))
    clean = f"lerobot-eval --policy.path={cfg} --env.type=aloha --env.task=AlohaTransferCube-v0"
    for extra in ([], ["--strict"]):
        code, out, _ = _card(capsys, clean, *extra)
        assert code == 0 and "PASS" in out.splitlines()[0] and "No known traps" in out


def test_json_and_markdown_together_exit_2(tmp_path, capsys):
    assert main(["check-eval", _cfg(tmp_path), "--json", "--markdown"]) == 2
    assert "pick one" in capsys.readouterr().err


def test_bad_input_is_a_plain_error_never_json(tmp_path, capsys):
    for bad in ["lerobot-eval --env.type=libero", "lerobot-eval --policy.path='x",
                f"lerobot-eval --policy.path={tmp_path / 'none'}"]:  # fmt: skip
        code, out, err = _card(capsys, bad)
        assert code == 2 and out == "" and err.startswith("relia: "), bad


def test_card_shows_notes_apart_from_traps():
    note = {"issue": "#5755", "text": "a note", "line": "- lerobot #5755: a note (u)"}
    d = {"verdict": "ok", "exit_code": 0, "policy": "lerobot/pi05_libero", "warnings": [],
         "notes": [note]}  # fmt: skip
    out = eval_card(d, 0, env="libero")
    assert "Worth knowing" in out and "#5755" in out and "PASS" in out.splitlines()[0]


def test_import_help_names_every_format(capsys):
    try:
        main(["import", "--help"])
    except SystemExit:
        pass
    out = " ".join(capsys.readouterr().out.split())
    for name in ("lerobot-eval", "inspect-robots", "vla-evaluation-harness", "IsaacLab-Arena",
                 ".csv"):  # fmt: skip
        assert name in out, name
