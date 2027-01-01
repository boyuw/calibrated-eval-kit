"""Negative tests: typed boundaries fail closed on malformed input.

Every case here is an input a real adapter/agent might plausibly emit
(bool confidence from JSON-ish code, NaN from a division, an extra
field after a prompt change, a stringified number). Each must raise
BoundaryError — silently coercing any of them would corrupt metrics.
"""

import math

import pytest

from evalkit.agent_runtime import (
    BoundaryError,
    Budget,
    Deadline,
    GuardedJudge,
    JudgeRequest,
    PromptTemplate,
    RetryPolicy,
    VersionedConfig,
    validate_confidence,
    validate_judge_output,
    validate_label,
)
from evalkit.harness import GoldenCase
from evalkit.judges import JudgeOutput


@pytest.mark.parametrize("bad", [
    True, False,                      # bool is not a confidence
    float("nan"), float("inf"), float("-inf"),
    -0.01, 1.01,                      # out of range
    "0.9", None, [0.9], {"c": 0.9},   # wrong types, no coercion
])
def test_confidence_rejects(bad):
    with pytest.raises(BoundaryError):
        validate_confidence(bad)


@pytest.mark.parametrize("good,expected", [(0, 0.0), (1, 1.0), (0.5, 0.5)])
def test_confidence_accepts(good, expected):
    assert validate_confidence(good) == expected


@pytest.mark.parametrize("bad", ["", "   ", None, 3, True, ["correct"]])
def test_label_rejects(bad):
    with pytest.raises(BoundaryError):
        validate_label(bad)


def test_label_strips():
    assert validate_label("  correct ") == "correct"


@pytest.mark.parametrize("bad", [
    None, "correct", 0.9, [],
    {},                                            # missing everything
    {"label": "correct"},                          # missing confidence
    {"confidence": 0.9},                           # missing label
    {"label": "correct", "confidence": 0.9, "score": 3},   # unknown field
    {"label": "correct", "confidence": "high"},
    {"label": "correct", "confidence": math.nan},
    {"label": None, "confidence": 0.9},
    {"label": "correct", "confidence": 0.9, "rationale": 42},
])
def test_judge_output_rejects(bad):
    with pytest.raises(BoundaryError):
        validate_judge_output(bad)


def test_judge_output_accepts_mapping_and_dataclass():
    assert validate_judge_output({"label": "correct", "confidence": 1}) == \
        JudgeOutput(label="correct", confidence=1.0)
    raw = JudgeOutput(label=" incorrect ", confidence=0.25, rationale="why")
    assert validate_judge_output(raw).label == "incorrect"


def test_legacy_bool_confidence_caught_by_strict_boundary():
    # Inherited debt: legacy JudgeOutput accepts True (bool is int).
    # The strict boundary is where that gets caught — documented in
    # reports/wo-agentic-1/EVAL_SPEC.md, behavior preserved elsewhere.
    legacy = JudgeOutput(label="correct", confidence=True)
    with pytest.raises(BoundaryError):
        validate_judge_output(legacy)


@pytest.mark.parametrize("kwargs", [
    {"id": "", "prompt": "q"},
    {"id": "r", "prompt": ""},
    {"id": "r", "prompt": "q", "reference": 4},
    {"id": "r", "prompt": "q", "human_label": ""},
    {"id": "r", "prompt": "q", "tags": "math"},       # str is not tag list
    {"id": "r", "prompt": "q", "tags": ("math", "")},
    {"id": 7, "prompt": "q"},
])
def test_request_rejects(kwargs):
    with pytest.raises(BoundaryError):
        JudgeRequest(**kwargs)


def test_request_from_dict_unknown_field():
    with pytest.raises(BoundaryError):
        JudgeRequest.from_dict({"id": "r", "prompt": "q", "temperature": 0.7})
    req = JudgeRequest.from_dict({"id": "r", "prompt": "q", "tags": ["math"]})
    assert req.tags == ("math",)
    assert JudgeRequest.from_dict(req.to_dict()) == req


@pytest.mark.parametrize("make", [
    lambda: Budget(max_calls=-1),
    lambda: Budget(max_calls=True),
    lambda: Budget(max_calls=1, max_cost_units=float("inf")),
    lambda: RetryPolicy(max_attempts=0),
    lambda: RetryPolicy(base_delay=-1),
    lambda: Deadline(-1),
    lambda: Deadline(float("nan")),
    lambda: PromptTemplate("", "v1", "{q}"),
    lambda: PromptTemplate("j", "", "{q}"),
    lambda: VersionedConfig("c", "v1", {"x": object()}),
    lambda: GoldenCase("g", "q", ""),
    lambda: GoldenCase("g", "q", "correct", min_confidence=1.5),
    lambda: GuardedJudge(object()),          # not callable, no judge()
    lambda: GuardedJudge(lambda p, r: None).judge("not-a-request"),
])
def test_constructors_fail_closed(make):
    with pytest.raises(BoundaryError):
        make()


def test_budget_charge_rejects_negative_cost():
    with pytest.raises(BoundaryError):
        Budget(max_calls=1).charge(-1)
