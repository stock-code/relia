from relia.robot.migrate import ensure_current


def test_current_local_checkpoint_is_used_as_is(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "policy_preprocessor.json").write_text("{}")
    assert ensure_current(str(tmp_path), cache=tmp_path / "cache") == str(tmp_path)


def test_converted_cache_is_reused(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    (old / "config.json").write_text("{}")  # no processor file: old format
    import re

    cached = tmp_path / "cache" / re.sub(r"[^A-Za-z0-9_.-]+", "_", str(old.resolve()))
    cached.mkdir(parents=True)
    (cached / "config.json").write_text("{}")
    (cached / "policy_preprocessor.json").write_text("{}")
    assert ensure_current(str(old), cache=tmp_path / "cache") == str(cached)
