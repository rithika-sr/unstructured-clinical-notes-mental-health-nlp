import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from text_rules import SEVERITY_MAPPING, classify_severity, preprocess_text  # noqa: E402


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I keep thinking about suicide", 3),
        ("I just want to die", 3),
        ("I feel hopeless and I can't cope", 2),
        ("had a panic attack at work", 2),
        ("feeling anxious about exams", 1),
        ("started therapy last week", 1),
    ],
)
def test_keywords_map_to_severity_levels(text, expected):
    assert classify_severity(text, original_label=1) == expected


def test_highest_severity_wins_when_several_levels_match():
    assert classify_severity("so depressed and hopeless, I want to end my life", 1) == 3
    assert classify_severity("depressed and worthless", 1) == 2


def test_posts_labelled_healthy_stay_no_risk_whatever_they_say():
    assert classify_severity("this movie made me want to die laughing", original_label=0) == 0


def test_flagged_posts_without_keywords_default_to_mild():
    assert classify_severity("not a great week honestly", original_label=1) == 1


def test_matching_is_case_insensitive_and_tolerates_apostrophe_variants():
    assert classify_severity("I CAN'T COPE", 1) == 2
    assert classify_severity("i cant cope", 1) == 1  # "can.t" needs a character between can and t
    assert classify_severity("SELF-HARM", 1) == 3


def test_word_boundaries_avoid_partial_matches():
    assert classify_severity("we sat downtown", 1) == 1  # default, not a match on "down"
    assert classify_severity("feeling down", 1) == 1


def test_preprocess_strips_urls_mentions_hashtags_and_digits():
    raw = "Check https://example.com/x and www.site.org @someone #MentalHealth 2024 rocks!!"
    assert preprocess_text(raw) == "check and mentalhealth rocks!!"


def test_preprocess_keeps_basic_punctuation_and_collapses_whitespace():
    assert preprocess_text("  Hello,   world.  Really?  ") == "hello, world. really?"
    assert preprocess_text("I can't sleep") == "i cant sleep"


def test_preprocess_handles_non_string_input():
    assert preprocess_text(None) == "none"
    assert preprocess_text(float("nan")) == "nan"


def test_severity_mapping_covers_all_four_classes():
    assert sorted(SEVERITY_MAPPING) == [0, 1, 2, 3]
