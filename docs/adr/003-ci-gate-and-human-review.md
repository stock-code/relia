# ADR-003: CI gate and human review of failure labels

*Date: 2026-11-14 · Status: accepted*

## Decision
1. **`relia gate main.jsonl candidate.jsonl` exits 1 only on clear evidence of a regression.** A
   cell (shared axis and severity) fails when the whole interval of the candidate's change sits
   below zero. The interval is family-wise: its confidence is Bonferroni-corrected for the number
   of cells, so checking 20 stress cells does not turn chance dips into failed builds. Cells it
   cannot settle are printed with the episodes that would settle them and never fail the build.
   Reason: a gate that fails at random gets switched off; "can't tell" is information, not a
   failure.
2. **`relia review <run>` is a local page, standard library only.** It shows a stratified sample of
   failures (default 5 per rule label, baseline episodes first) with their clips; a person
   confirms the rule's label or picks another, with an optional note. Verdicts append to
   `reviews.jsonl` beside the rows. Stratifying measures every label's accuracy, not just the
   most common one's.
3. **The report shows rule accuracy with an interval** ("Checked by a person: k of n sampled labels
   confirmed"), and nothing when no review exists. Claude does not record verdicts on real runs:
   the number means a person looked.

## Consequences
- The core still imports without torch; both features run in CI and are tested end to end
  (including a real HTTP round trip on the review server).
- First real use: `relia gate runs/act/episodes.jsonl runs/act_replan50/episodes.jsonl` passes,
  with all four shared cells "unsettled" (baseline 80% → 74%, about 650 episodes each to settle).
