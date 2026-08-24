"""Consistency-response parsing and prompt construction."""

import pytest

from qxr.oracle import make_consistency_prompt, parse_consistency_response


@pytest.mark.parametrize(
    "text,expected",
    [
        ("CONSISTENT", False),
        ("INCONSISTENT", True),
        ("consistent", False),
        ("inconsistent", True),
        ("  Answer: INCONSISTENT  ", True),
        ("The set is CONSISTENT.", False),
        ("<think>reasoning here</think> INCONSISTENT", True),
        ("<reasoning>weigh it</reasoning>\nCONSISTENT", False),
    ],
)
def test_parses_labels(text, expected):
    assert parse_consistency_response(text) is expected


def test_consistent_not_confused_with_inconsistent_substring():
    # "CONSISTENT" is a substring of "INCONSISTENT"; word-boundary match must
    # still return the INCONSISTENT verdict here.
    assert parse_consistency_response("INCONSISTENT") is True
    assert parse_consistency_response("CONSISTENT") is False


def test_unparseable_raises():
    with pytest.raises(ValueError):
        parse_consistency_response("maybe? unsure")


def test_prompt_includes_all_facts_and_labels():
    prompt = make_consistency_prompt(["A before B", "B before A"])
    assert "A before B" in prompt
    assert "B before A" in prompt
    assert "CONSISTENT" in prompt and "INCONSISTENT" in prompt


def test_prompt_includes_background_when_context_present():
    prompt = make_consistency_prompt(["X"], context=["Y is true"])
    assert "Background" in prompt
    assert "Y is true" in prompt


def test_prompt_omits_background_when_no_context():
    prompt = make_consistency_prompt(["X"])
    assert "Background" not in prompt
