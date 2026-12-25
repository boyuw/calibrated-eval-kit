"""Synthetic tests for evalkit.verifiability. No network, no real data."""

import pytest

from evalkit.verifiability import (
    GatePolicy,
    calibration_summary,
    evaluate_gate,
    issue_certificate,
    validate_certificate,
)


def _records(conf, correct_flags):
    return [(conf, flag) for flag in correct_flags]


def test_summary_empty_is_none_not_zero():
    s = calibration_summary([])
    assert s["n"] == 0 and s["ece"] is None and s["brier"] is None


def test_summary_perfectly_calibrated_extremes():
    s = calibration_summary([(1.0, True)] * 10 + [(0.0, False)] * 10)
    assert s["accuracy"] == 0.5
    assert s["ece"] == pytest.approx(0.0)
    assert s["brier"] == pytest.approx(0.0)


def test_summary_overconfidence_shows_in_ece_and_brier():
    # 90% confident, 50% right.
    s = calibration_summary(_records(0.9, [True, False] * 50))
    assert s["ece"] == pytest.approx(0.4)
    assert s["brier"] == pytest.approx(0.41)


def test_summary_rejects_bad_confidence():
    with pytest.raises(ValueError):
        calibration_summary([(1.5, True)])
    with pytest.raises(ValueError):
        calibration_summary([(0.5, "yes")])


def test_summary_accepts_mappings():
    s = calibration_summary([{"confidence": 0.8, "correct": True}] * 5)
    assert s["n"] == 5 and s["accuracy"] == 1.0


def _good_candidate():
    return calibration_summary(_records(0.8, [True] * 80 + [False] * 20))


def _worse_incumbent():
    return calibration_summary(_records(0.9, [True] * 70 + [False] * 30))


def test_gate_adopts_clear_improvement():
    gate = evaluate_gate(_good_candidate(), _worse_incumbent(), 0, 25)
    assert gate["decision"] == "ADOPT"
    assert gate["policy_hash"]


def test_gate_sealed_regression_blocks_despite_improvement():
    gate = evaluate_gate(_good_candidate(), _worse_incumbent(), 1, 25)
    assert gate["decision"] == "BLOCK"


def test_gate_thin_evidence_abstains():
    thin = calibration_summary(_records(0.8, [True] * 8 + [False] * 2))
    gate = evaluate_gate(thin, _worse_incumbent(), 0, 25)
    assert gate["decision"] == "ABSTAIN"


def test_gate_missing_sealed_set_abstains():
    gate = evaluate_gate(_good_candidate(), _worse_incumbent(), 0, 0)
    assert gate["decision"] == "ABSTAIN"


def test_gate_ece_ceiling_blocks():
    overconfident = calibration_summary(_records(0.99, [True] * 80 + [False] * 20))
    gate = evaluate_gate(overconfident, _worse_incumbent(), 0, 25)
    assert gate["decision"] == "BLOCK"


def test_gate_small_improvement_abstains():
    candidate = calibration_summary(_records(0.8, [True] * 80 + [False] * 20))
    incumbent = calibration_summary(_records(0.81, [True] * 80 + [False] * 20))
    gate = evaluate_gate(candidate, incumbent, 0, 25)
    assert gate["decision"] == "ABSTAIN"


def test_policy_hash_is_deterministic_and_sensitive():
    assert GatePolicy().policy_hash() == GatePolicy().policy_hash()
    assert GatePolicy().policy_hash() != GatePolicy(max_ece=0.2).policy_hash()


def _adopt_gate():
    return evaluate_gate(_good_candidate(), _worse_incumbent(), 0, 25)


def test_certificate_issues_with_bounded_claims():
    cert = issue_certificate(
        subject="candidate judge v2",
        evidence_label="held_out",
        summary=_good_candidate(),
        gate=_adopt_gate(),
        may_claim=["ECE at or below 0.10 on the named held-out item set"],
        may_not_claim=["accuracy on unseen task families"],
        expires="2027-01-31",
        item_set_id="heldout-2026-12",
    )
    assert validate_certificate(cert) == []
    assert cert["certificate_hash"]


def test_certificate_rejects_overclaim_language():
    with pytest.raises(ValueError, match="overclaim"):
        issue_certificate(
            subject="candidate judge v2",
            evidence_label="held_out",
            summary=_good_candidate(),
            gate=_adopt_gate(),
            may_claim=["guaranteed correct on all inputs"],
            may_not_claim=["nothing"],
            expires="2027-01-31",
        )


def test_certificate_synthetic_cannot_claim_production():
    with pytest.raises(ValueError, match="synthetic"):
        issue_certificate(
            subject="candidate judge v2",
            evidence_label="synthetic",
            summary=_good_candidate(),
            gate=_adopt_gate(),
            may_claim=["performs well in production"],
            may_not_claim=["unseen task families"],
            expires="2027-01-31",
        )


def test_certificate_requires_adopt_and_may_not_claim():
    blocked = evaluate_gate(_good_candidate(), _worse_incumbent(), 2, 25)
    with pytest.raises(ValueError):
        issue_certificate(
            subject="candidate judge v2",
            evidence_label="held_out",
            summary=_good_candidate(),
            gate=blocked,
            may_claim=["ECE within ceiling on the named set"],
            may_not_claim=["unseen families"],
            expires="2027-01-31",
        )
    with pytest.raises(ValueError, match="may_not_claim"):
        issue_certificate(
            subject="candidate judge v2",
            evidence_label="held_out",
            summary=_good_candidate(),
            gate=_adopt_gate(),
            may_claim=["ECE within ceiling on the named set"],
            may_not_claim=[],
            expires="2027-01-31",
        )
