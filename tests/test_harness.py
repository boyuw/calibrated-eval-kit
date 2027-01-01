"""Golden/negative harness, sealed manifest, replay, HL proposer + gate."""

import copy

import pytest

from evalkit.agent_runtime import BoundaryError
from evalkit.harness import (
    GoldenCase,
    NegativeCase,
    ReplayMismatch,
    SealedManifest,
    assert_no_new_violations,
    evaluate_threshold_candidate,
    new_violations,
    propose_threshold,
    record_run,
    replay_run,
    run_harness,
    run_negative_cases,
    sealed_gate,
    threshold_score,
)
from evalkit.judges import JudgeOutput, MockJudge
from evalkit.verifiability import GatePolicy

CASES = [
    GoldenCase("g1", "capital of Australia?", "correct", reference="Canberra",
               min_confidence=0.5),
    GoldenCase("g2", "2+2?", "correct", reference="4"),
    GoldenCase("g3", "sky colour?", "incorrect", reference="blue"),
]
GOOD = MockJudge({
    "capital of Australia?": ("correct", 0.9),
    "2+2?": ("correct", 0.8),
    "sky colour?": ("incorrect", 0.7),
})


def test_golden_harness_passes_good_judge():
    result = run_harness(CASES, GOOD)
    assert result.ok
    assert result.passed_ids == ("g1", "g2", "g3")


def test_harness_can_fail_wrong_and_hedged_judges():
    wrong = MockJudge({}, default_label="correct", default_confidence=0.9)
    result = run_harness(CASES, wrong)
    assert not result.ok
    assert result.violation_ids == {"g3"}
    hedged = MockJudge({"capital of Australia?": ("correct", 0.3)},
                       default_label="correct", default_confidence=0.9)
    result2 = run_harness(CASES, hedged)
    assert "g1" in result2.violation_ids  # below min_confidence
    assert "g3" in result2.violation_ids


def test_harness_judge_exception_is_violation_not_crash():
    def boom(prompt, reference):
        raise RuntimeError("adapter exploded")

    result = run_harness(CASES, boom)
    assert len(result.violations) == 3
    assert all("RuntimeError" in v.reason for v in result.violations)


def test_harness_rejects_duplicate_case_ids():
    with pytest.raises(BoundaryError):
        run_harness([CASES[0], CASES[0]], GOOD)


def test_harness_deterministic_trace_hash():
    assert run_harness(CASES, GOOD).trace_hash == run_harness(CASES, GOOD).trace_hash


def test_negative_cases_all_rejected():
    negatives = [
        NegativeCase("n1", {"label": "correct", "confidence": 1.5}, "range"),
        NegativeCase("n2", {"label": "", "confidence": 0.5}, "empty label"),
        NegativeCase("n3", {"label": "correct", "confidence": True}, "bool"),
        NegativeCase("n4", {"label": "correct"}, "missing confidence"),
        NegativeCase("n5", "correct", "not a mapping"),
    ]
    result = run_negative_cases(negatives)
    assert result.ok and len(result.passed_ids) == 5


def test_negative_case_accepted_output_is_violation():
    result = run_negative_cases(
        [NegativeCase("n1", {"label": "correct", "confidence": 0.5}, "valid!")]
    )
    assert not result.ok


# -- sealed manifest / no-new-violation --------------------------------------

def test_sealed_manifest_verify_and_drift():
    manifest = SealedManifest.from_cases(CASES)
    manifest.verify(CASES)
    manifest.verify(list(reversed(CASES)))  # order does not matter
    drifted = [CASES[0], CASES[1],
               GoldenCase("g3", "sky colour?", "correct", reference="blue")]
    with pytest.raises(BoundaryError):
        manifest.verify(drifted)


def test_no_new_violations_delta():
    baseline = run_harness(CASES, MockJudge({}, default_label="correct",
                                            default_confidence=0.9))
    assert baseline.violation_ids == {"g3"}
    candidate = run_harness(CASES, GOOD)
    assert new_violations(baseline, candidate) == ()
    assert_no_new_violations(baseline, candidate)
    worse = run_harness(CASES, MockJudge({}, default_label="incorrect",
                                         default_confidence=0.9))
    assert {v.case_id for v in new_violations(baseline, worse)} == {"g1", "g2"}
    with pytest.raises(BoundaryError):
        assert_no_new_violations(baseline, worse)


# -- deterministic replay -----------------------------------------------------

def test_replay_roundtrip_and_determinism():
    record = record_run(CASES, GOOD)
    assert record_run(CASES, GOOD)["record_hash"] == record["record_hash"]
    assert replay_run(record, GOOD) == {
        "ok": True, "n": 3, "record_hash": record["record_hash"]}


def test_replay_detects_tampered_record():
    record = record_run(CASES, GOOD)
    tampered = copy.deepcopy(record)
    tampered["outputs"][0]["confidence"] = 0.01
    with pytest.raises(ReplayMismatch):
        replay_run(tampered, GOOD)


def test_replay_detects_changed_judge():
    record = record_run(CASES, GOOD)
    changed = MockJudge({}, default_label="incorrect", default_confidence=0.5)
    with pytest.raises(ReplayMismatch):
        replay_run(record, changed)


def test_replay_rejects_unknown_version():
    record = record_run(CASES, GOOD)
    record["version"] = "replay-v99"
    with pytest.raises(BoundaryError):
        replay_run(record, GOOD)


# -- HL proposer + sealed gate ------------------------------------------------

DEV = [(0.95, True)] * 8 + [(0.6, False)] * 4 + [(0.55, True)] * 2
SEALED_GOOD = [(0.95, True)] * 20 + [(0.4, False)] * 5
POLICY = GatePolicy(min_items=10, max_ece=0.5, sealed_min_total=10)


def test_threshold_score():
    assert threshold_score([(0.9, True), (0.9, False), (0.1, False)], 0.5) == 0
    assert threshold_score([(0.9, True)], 0.95) == 0  # abstain
    with pytest.raises(BoundaryError):
        threshold_score([], 1.5)


def test_proposer_climbs_on_dev_only():
    proposal = propose_threshold(DEV, start=0.5, step=0.05)
    # Accepting the 0.6-confidence wrong verdicts costs more than the
    # 0.55 correct ones gain: optimum sits above 0.6.
    assert proposal["threshold"] > 0.6
    assert proposal["dev_score"] == 8
    assert propose_threshold(DEV) == propose_threshold(DEV)  # deterministic


def test_proposer_rejects_empty_dev():
    with pytest.raises(BoundaryError):
        propose_threshold([])


def test_sealed_gate_adopts_clean_candidate():
    decision = sealed_gate(0.65, SEALED_GOOD, policy=POLICY)
    assert decision["decision"] == "ADOPT"
    assert decision["sealed_failures"] == 0


def test_sealed_failure_blocks_even_if_dev_improves():
    sealed_bad = SEALED_GOOD + [(0.99, False)]  # one confident wrong verdict
    result = evaluate_threshold_candidate(DEV, sealed_bad, policy=POLICY)
    assert result["proposal"]["dev_score"] == 8  # dev looks great
    assert result["gate"]["decision"] == "BLOCK"  # sealed decides
    assert result["gate"]["sealed_failures"] == 1


def test_thin_sealed_set_abstains():
    decision = sealed_gate(0.65, [(0.95, True)] * 3, policy=POLICY)
    assert decision["decision"] == "ABSTAIN"


def test_full_loop_adopts():
    result = evaluate_threshold_candidate(DEV, SEALED_GOOD, policy=POLICY)
    assert result["gate"]["decision"] == "ADOPT"
    assert result["proposal"]["threshold"] > 0.6


def test_records_validated_fail_closed():
    with pytest.raises(BoundaryError):
        propose_threshold([(0.9, "yes")])
    with pytest.raises(BoundaryError):
        sealed_gate(0.5, [(1.5, True)], policy=POLICY)
    with pytest.raises(BoundaryError):
        sealed_gate(0.5, [(True, True)], policy=POLICY)
