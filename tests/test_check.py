"""Tester: `relia check` warns about the traps a first run falls into and estimates the cost."""

from relia.core.check import LANGUAGE_POLICIES, advice, estimate


def test_vla_without_instruction_is_warned_about():
    lines = advice("smolvla", None, "aloha")
    assert any("--instruction" in line and "gym id" in line for line in lines)
    assert advice("smolvla", "Pick up the cube", "aloha") == []
    assert advice("act", None, "aloha") == []
    assert {"smolvla", "pi0", "pi05"} <= LANGUAGE_POLICIES


def test_estimate_counts_the_default_run_and_converts_to_time():
    # 200 baseline + 7 axes x 3 severities x 40 = 1,040 episodes at 2.5 s each
    e = estimate(2.5, n=200, n_stress=40, axes=7, severities=3)
    assert e.episodes == 1040
    assert e.sentence == "A default run is 1,040 episodes: about 43 min at 2.5 s per episode."
    assert estimate(6.0, 50, 20, 0, 3).sentence.startswith(
        "A default run is 50 episodes: about 5 min"
    )
