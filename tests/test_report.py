import random

from relia import store
from relia.report import Rate, breaking_point, paired_outcomes, summary_text, write_report


def ep(run, seed, axis="baseline", sev=0.0, ok=True, rewards=None, task="AlohaTransferCube-v0"):
    r = rewards or ([0, 1, 2, 4] if ok else [0, 1, 1])
    from relia.taxonomy import classify

    return store.Episode(
        run, f"models/{run}", "aloha", task, seed, axis, sev, ok, len(r), r, classify(task, r, ok)
    )


def make_run(tmp_path, name, p_base, stress, n=200, n_stress=40, seed=0):
    rng = random.Random(seed)
    eps = [ep(name, 1000 + i, ok=rng.random() < p_base) for i in range(n)]
    for axis, sev, p in stress:
        eps += [ep(name, 1000 + i, axis, sev, rng.random() < p) for i in range(n_stress)]
    f = tmp_path / name / "episodes.jsonl"
    store.append(f, eps)
    return f, eps


def test_breaking_point_is_first_clear_drop():
    base = Rate(160, 200)  # 80%, interval ~74-85
    curve = [(0.25, Rate(31, 40)), (0.5, Rate(20, 40)), (1.0, Rate(5, 40))]
    assert breaking_point(base, curve) == 0.5
    assert breaking_point(base, [(1.0, Rate(30, 40))]) is None


def test_paired_outcomes_pair_by_seed():
    a = [ep("a", s, ok=s % 2 == 0) for s in range(10)]
    b = [ep("b", s, ok=True) for s in reversed(range(10))]
    oa, ob, paired = paired_outcomes(a, b, "baseline", 0.0)
    assert paired and oa == [s % 2 == 0 for s in range(10)] and ob == [True] * 10


def test_report_numbers_come_from_the_rows(tmp_path):
    fa, a = make_run(tmp_path, "act", 0.7, [("brightness", 1.0, 0.2), ("latency", 1.0, 0.7)])
    fb, _ = make_run(tmp_path, "act_replan50", 0.9, [("brightness", 1.0, 0.5)], seed=1)
    out = write_report([fa, fb], tmp_path / "report.html", published={"act": 0.83})
    html = out.read_text()
    k = sum(e.success for e in a if e.axis == "baseline")
    assert f"{round(k / 200 * 100)}%" in html and "n=200" in html
    assert "What breaks act" in html and "How act fails" in html
    assert "Is the other policy better?" in html and "paired exact p" in html
    assert "Model card says" in html
    assert html.index("brightness") < html.index("latency")  # most damaging axis first


def fixed_cell(name, axis, sev, k, n, fail_rewards=None):
    return [
        ep(name, 1000 + i, axis, sev, ok=i < k, rewards=None if i < k else fail_rewards)
        for i in range(n)
    ]


def test_summary_ranks_axes_by_earliest_break_and_uses_baseline_failures(tmp_path):
    # Shape of the real ACT run: both noise axes break at 0.5, action noise harder.
    eps = fixed_cell("act", "baseline", 0.0, 161, 200, fail_rewards=[0, 1, 1, 2, 2, 1])
    for axis, rates in {
        "noise": (30, 15, 0),
        "action_noise": (30, 0, 0),
        "occlusion": (29, 24, 18),
        "brightness": (28, 27, 31),
    }.items():
        for sev, k in zip((0.25, 0.5, 1.0), rates, strict=True):
            eps += fixed_cell("act", axis, sev, k, 40, fail_rewards=[0, 0, 0])
    f = tmp_path / "act" / "episodes.jsonl"
    store.append(f, eps)
    text = summary_text([f])
    weakness = next(line for line in text.splitlines() if "weakness" in line)
    assert "action noise" in weakness and "from severity 0.5" in weakness
    assert "Also breaks under: noise (from 0.5), occlusion (from 0.5)" in text
    assert "Holds up under: brightness" in text
    # Failure mode comes from baseline episodes only, not stressed ones.
    assert "dropped: lifted the cube, never reached the handover (39 of 39" in text


def test_summary_compares_every_policy_against_the_first(tmp_path):
    fa, _ = make_run(tmp_path, "act", 0.8, [])
    fb, _ = make_run(tmp_path, "act_replan50", 0.8, [], seed=1)
    fc, _ = make_run(tmp_path, "smolvla", 0.1, [], seed=2)
    text = summary_text([fa, fb, fc])
    heads = [line for line in text.splitlines() if "Head to head" in line]
    assert len(heads) == 2 and "smolvla" in heads[1] and "act is better than smolvla" in heads[1]


def test_combined_axis_is_described_in_tiles_and_summary(tmp_path):
    combo = "brightness+camera_shift"
    eps = fixed_cell("aug", "baseline", 0.0, 190, 200) + fixed_cell("aug", combo, 1.0, 5, 40)
    f = tmp_path / "aug" / "episodes.jsonl"
    store.append(f, eps)
    html = write_report([f], tmp_path / "report.html").read_text()
    both = "60% darker camera image + camera image shifted by 12% of its width"
    assert '<p class="meta"></p>' not in html
    assert html.count(both) >= 2  # tile subtitle and the biggest-weakness line
    assert "brightness + camera shift" in html and combo not in html


def test_comparing_runs_says_training_seeds_were_not_checked(tmp_path):
    """Changing only the training seed moved one so101-sim checkpoint by 17 points (finding 17):
    a paired gap between two runs is for those weights, not for the recipe or data."""
    from relia.report import markdown_card

    a, _ = make_run(tmp_path, "a", 0.7, [], n=40)
    b, _ = make_run(tmp_path, "b", 0.8, [], n=40)
    note = "one trained checkpoint per run, so training-seed variation is not checked"
    assert note in markdown_card([a, b])
    assert note in write_report([a, b], tmp_path / "r.html").read_text()
    assert note not in markdown_card([a])
    assert note not in write_report([a], tmp_path / "one.html").read_text()


def test_one_policy_split_across_files_gets_no_seed_caveat(tmp_path):
    from relia.report import markdown_card

    f1 = tmp_path / "x1" / "episodes.jsonl"
    f2 = tmp_path / "x2" / "episodes.jsonl"
    store.append(f1, [ep("act", 1000 + i, ok=i % 2 == 0) for i in range(20)])
    store.append(f2, [ep("act", 1000 + i, "brightness", 1.0, i % 3 == 0) for i in range(20)])
    note = "training-seed variation is not checked"
    assert note not in markdown_card([f1, f2])
    assert note not in write_report([f1, f2], tmp_path / "r.html").read_text()
