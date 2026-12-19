from relia.core.store import Episode, append, read
from relia.core.taxonomy import NO_RULE, classify, known_tasks


def test_success_has_no_label():
    assert classify("AlohaTransferCube-v0", [0, 1, 2, 4], True) is None


def test_aloha_stage_reached_is_the_label():
    t = "AlohaTransferCube-v0"
    assert classify(t, [0, 0, 0], False) == "never touched the cube"
    assert classify(t, [0, 1, 1], False) == "touched the cube, never lifted it"
    assert classify(t, [0, 1, 1, 2, 2], False) == "lifted the cube, never reached the handover"


def test_aloha_drop_after_lifting_is_its_own_label():
    t = "AlohaTransferCube-v0"
    assert (
        classify(t, [0, 1, 1, 2, 2, 1, 0], False)
        == "dropped: lifted the cube, never reached the handover"
    )
    assert classify(t, [0, 2, 2, 4, 4, 1], False) == "completed, then lost it"
    assert classify(t, [0, 1, 0], False) == "touched the cube, never lifted it"  # below drop_from


def test_pusht_bands_and_regression():
    t = "PushT-v0"
    assert classify(t, [0.0, 0.1], False) == "barely moved the block toward the goal"
    assert classify(t, [0.2, 0.5, 0.6], False) == "pushed partway, stopped short"
    assert classify(t, [0.5, 0.9, 0.88], False) == "near miss: over 80% of the goal covered"
    assert classify(t, [0.5, 0.9, 0.3], False) == "got close, then pushed it back out"


def test_unknown_task_says_so_instead_of_guessing():
    assert classify("SomethingElse-v0", [0, 1], False) == NO_RULE
    assert "PushT-v0" in known_tasks()


def test_store_round_trip(tmp_path):
    p = tmp_path / "runs" / "x.jsonl"
    e = Episode(
        "r", "pol", "aloha", "AlohaTransferCube-v0", 7, "baseline", 0.0, False, 3, [0, 1, 1]
    )
    e.label = classify(e.task, e.rewards, e.success)
    assert append(p, [e, e]) == 2
    back = read(p)
    assert back == [e, e] and back[0].cell == (e.axis, e.severity)


def test_label_source_matches_how_the_task_scores_progress():
    from relia.core.taxonomy import label_source

    assert "contact checks" in label_source("AlohaTransferCube-v0")
    assert "coverage" in label_source("PushT-v0") and "contact" not in label_source("PushT-v0")
    assert label_source("Unknown-v0") == ""


def test_relabel_menu_matches_what_rules_emit():
    """The review page's label menu must offer exactly what classify can return."""
    import itertools

    from relia.core.taxonomy import STAGES, labels

    for task in STAGES:
        emitted = {
            classify(task, [0.0, float(best), float(best), float(final), float(final)], False)
            for best, final in itertools.product(range(len(STAGES[task]["names"])), repeat=2)
            if final <= best
        }
        assert emitted == set(labels(task)), task


def test_a_one_frame_stage_blip_does_not_count_as_reaching_it():
    """Real finding (human review, seed 1046): two one-frame 'lifted' blips were a nudge."""
    t = "AlohaTransferCube-v0"
    blip = [0.0] * 294 + [2.0] + [0.0] * 2 + [2.0] + [0.0] * 102
    assert classify(t, blip, False) == "touched the cube, never lifted it"
    held = [0.0] * 100 + [1.0] * 5 + [2.0] * 12 + [0.0] * 50
    assert classify(t, held, False) == "dropped: lifted the cube, never reached the handover"
    lifted_kept = [0.0] * 100 + [2.0] * 30
    assert classify(t, lifted_kept, False) == "lifted the cube, never reached the handover"


def test_contact_by_any_robot_part_counts_as_a_touch():
    """Real finding (second review): 3 of 5 'never touched' episodes touched the cube with a part
    the reward ignores (it only checks one finger): seed 1069 for 47 steps, 1015 for one frame,
    and 1018 between contact reads, seen only because the cube moved."""
    t = "AlohaTransferCube-v0"
    flat = [0.0] * 50
    touched = "touched the cube, never lifted it"
    assert classify(t, flat, False) == "never touched the cube"  # no contact data: reward only
    assert classify(t, flat, False, contact_hold=0, moved_mm=1.0) == "never touched the cube"
    assert classify(t, flat, False, contact_hold=1) == touched  # a nudge is still a touch
    assert classify(t, flat, False, contact_hold=0, moved_mm=40.0) == touched
    lifted = [0.0] * 10 + [2.0] * 20
    assert (
        classify(t, lifted, False, contact_hold=6) == "lifted the cube, never reached the handover"
    )


def test_insertion_counts_both_parts_touched_by_any_robot_part():
    from relia.core.taxonomy import STAGES, classify

    assert len(STAGES["AlohaInsertion-v0"]["contact_geom"]) == 2  # the peg and the socket
    r = [0.0] * 50
    assert classify("AlohaInsertion-v0", r, False) == "never grasped both parts"
    assert classify("AlohaInsertion-v0", r, False, contact_hold=3) == (
        "touched both parts, never lifted them"
    )


def test_a_run_folder_reads_its_episodes_file(tmp_path):
    # `relia import --out X` writes X/episodes.jsonl; X itself should work wherever rows are read.
    e = Episode("r", "pol", "aloha", "AlohaTransferCube-v0", 7, "baseline", 0.0, True, 3, [1])
    append(tmp_path / "episodes.jsonl", [e])
    assert read(tmp_path) == [e]


def test_so101_pick_failures_are_labelled_by_stage():
    # so101-sim stages: 0 nothing, 1 a robot part touches the box, 2 box lifted 2 cm, 3 lifted
    # 5 cm (success). Contact or the box sliding 5 mm counts as a touch, as on ALOHA.
    from relia.core.taxonomy import SO101_PICK, classify, labels

    assert classify(SO101_PICK, [0, 0, 0], False) == "never touched the box"
    assert classify(SO101_PICK, [0, 1, 1, 0], False) == "touched the box, never lifted it"
    assert classify(SO101_PICK, [0, 0, 0], False, contact_hold=0, moved_mm=8) == (
        "touched the box, never lifted it"
    )
    assert classify(SO101_PICK, [0, 1, 2, 2, 2], False) == "lifted the box, short of 5 cm"
    assert classify(SO101_PICK, [0, 1, 2, 2, 1, 0], False) == (
        "dropped: lifted the box, short of 5 cm"
    )
    assert classify(SO101_PICK, [0, 1, 2, 3], True) is None
    assert "dropped: lifted the box, short of 5 cm" in labels(SO101_PICK)


def test_so101_rows_use_the_pick_rules_whatever_task_text_they_were_given():
    from test_report import ep

    from relia.core.taxonomy import SO101_PICK, rule_task

    e = ep("a", 0, task="pick up the box")
    assert rule_task(e) == "pick up the box"
    e.setup = {"robot": "so101-sim"}
    assert rule_task(e) == SO101_PICK
