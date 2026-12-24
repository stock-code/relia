"""A finding's title that gives a share of something public also says what it is a share of.

Two audits first said "half of public datasets" and "one public checkpoint in five" when the share
was of the ones with readable stats, and of LIBERO checkpoints. Titles travel without their body.
"""

import re
from pathlib import Path

FINDINGS = Path(__file__).parents[1] / "docs" / "findings.md"
SHARE = re.compile(
    r"\d+(\.\d+)?%|\b\d+ (of|in) \d+\b"
    r"|\b(half|third|quarter|fifth|sixth|tenth)s?\b"
    r"|\bin (two|three|four|five|six|seven|eight|nine|ten|\d+)\b",
    re.I,
)
# What the share is counted over. A new audit with another denominator adds its own words here.
SCOPE = re.compile(r"with readable stats|public LIBERO checkpoint", re.I)


def unscoped(title: str) -> bool:
    return bool("public" in title.lower() and SHARE.search(title) and not SCOPE.search(title))


def test_the_rule_catches_the_titles_that_were_wrong():
    assert unscoped("Half of public LeRobot datasets store a camera std that can't be right")
    assert unscoped("The plain eval command hits a trap on about one public checkpoint in five")
    assert unscoped("84 of 170 public datasets have wrong camera stats")
    assert not unscoped("Half of public LeRobot datasets with readable stats store a wrong std")
    assert not unscoped("Changing only the training seed moved ACT 17 points")


def test_every_finding_title_names_its_denominator():
    titles = re.findall(r"^## (\d+\w*\. .+)$", FINDINGS.read_text(), re.M)
    assert len(titles) >= 19
    assert [t for t in titles if unscoped(t)] == []
