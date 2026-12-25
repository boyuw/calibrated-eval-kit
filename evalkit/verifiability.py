"""Verifiability layer: calibration summary, adoption gate, certificate.

Generic, dependency-free helpers that turn a calibration measurement into
an explicit ADOPT / BLOCK / ABSTAIN decision and a bounded certificate.

Design rules:
- A sealed-regression failure blocks adoption even if averages improve.
- Thin evidence abstains; it never soft-passes.
- A certificate states what may and may not be claimed, carries an
  evidence label and an expiry, and rejects overclaim language.
- Synthetic evidence can never support real-world or production claims.

This module measures and gates; it does not call models, fetch data, or
certify that any system is correct outside the evaluated item set.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping, Sequence

OVERCLAIM_PHRASES = (
    "guaranteed",
    "guarantee",
    "proves",
    "proven correct",
    "production-ready",
    "production ready",
    "universally",
    "zero risk",
    "no risk",
    "state-of-the-art",
    "state of the art",
    "always correct",
    "never fails",
    "fully calibrated",
    "perfectly calibrated",
)

REAL_WORLD_PHRASES = (
    "real-world",
    "real world",
    "in production",
    "production traffic",
    "live traffic",
    "users will",
    "customers will",
)

EVIDENCE_LABELS = ("synthetic", "held_out", "live_sample", "mixed")


def _as_pair(record) -> tuple[float, bool]:
    """Accept (confidence, correct) tuples or mapping records."""
    if isinstance(record, Mapping):
        conf = record["confidence"]
        correct = record["correct"]
    else:
        conf, correct = record
    conf = float(conf)
    if not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
        raise ValueError(f"confidence must be finite and in [0, 1], got {conf!r}")
    if not isinstance(correct, bool):
        raise ValueError(f"correct must be bool, got {correct!r}")
    return conf, correct


def calibration_summary(records: Iterable, bins: int = 10) -> dict:
    """ECE, Brier score, accuracy and per-bin detail for judged items.

    Each record is a (confidence, correct) pair or a mapping with
    ``confidence`` / ``correct`` keys. Empty input returns n=0 with
    None metrics rather than a fabricated zero.
    """
    if bins < 1:
        raise ValueError("bins must be >= 1")
    pairs = [_as_pair(r) for r in records]
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "accuracy": None,
            "mean_confidence": None,
            "ece": None,
            "brier": None,
            "bins": [],
        }
    accuracy = sum(1 for _, c in pairs if c) / n
    mean_conf = sum(conf for conf, _ in pairs) / n
    brier = sum((conf - (1.0 if c else 0.0)) ** 2 for conf, c in pairs) / n

    bin_rows = []
    ece = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        members = [
            (conf, c)
            for conf, c in pairs
            if lo <= conf < hi or (i == bins - 1 and conf == 1.0)
        ]
        if not members:
            bin_rows.append(
                {"lo": lo, "hi": hi, "n": 0, "mean_confidence": None,
                 "accuracy": None, "gap": None}
            )
            continue
        b_conf = sum(conf for conf, _ in members) / len(members)
        b_acc = sum(1 for _, c in members if c) / len(members)
        gap = abs(b_acc - b_conf)
        ece += (len(members) / n) * gap
        bin_rows.append(
            {"lo": lo, "hi": hi, "n": len(members),
             "mean_confidence": b_conf, "accuracy": b_acc, "gap": gap}
        )
    return {
        "n": n,
        "accuracy": accuracy,
        "mean_confidence": mean_conf,
        "ece": ece,
        "brier": brier,
        "bins": bin_rows,
    }


@dataclass(frozen=True)
class GatePolicy:
    """Pre-registered adoption thresholds. Hash-lock before evaluating."""

    min_items: int = 100
    max_ece: float = 0.10
    # Candidate Brier may be at most this much worse than the incumbent.
    max_brier_regression: float = 0.0
    # Improvement below this is treated as undecided, not adoption.
    min_brier_improvement: float = 0.005
    sealed_min_total: int = 1

    def policy_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()


def evaluate_gate(
    candidate: Mapping,
    incumbent: Mapping | None,
    sealed_failures: int,
    sealed_total: int,
    policy: GatePolicy | None = None,
) -> dict:
    """Decide ADOPT / BLOCK / ABSTAIN for a candidate judge or harness change.

    Order matters: sealed regressions block first, thin evidence abstains,
    calibration ceilings block, and only a clear Brier improvement adopts.
    """
    policy = policy or GatePolicy()
    reasons: list[str] = []

    if sealed_failures < 0 or sealed_total < 0 or sealed_failures > sealed_total:
        raise ValueError("sealed failure counts are inconsistent")
    if sealed_failures > 0:
        return _decision("BLOCK", [f"sealed regression failures: {sealed_failures}/{sealed_total}"], policy)
    if sealed_total < policy.sealed_min_total:
        reasons.append(
            f"sealed regression set too small: {sealed_total} < {policy.sealed_min_total}"
        )
        return _decision("ABSTAIN", reasons, policy)
    if candidate.get("n", 0) < policy.min_items:
        reasons.append(f"thin evidence: n={candidate.get('n', 0)} < {policy.min_items}")
        return _decision("ABSTAIN", reasons, policy)
    if candidate.get("ece") is None or candidate.get("brier") is None:
        return _decision("ABSTAIN", ["candidate metrics missing"], policy)
    if candidate["ece"] > policy.max_ece:
        reasons.append(f"ECE {candidate['ece']:.4f} exceeds ceiling {policy.max_ece:.4f}")
        return _decision("BLOCK", reasons, policy)
    if incumbent is not None and incumbent.get("brier") is not None:
        delta = incumbent["brier"] - candidate["brier"]  # positive = better
        if delta < -policy.max_brier_regression:
            reasons.append(
                f"Brier regressed by {-delta:.4f} beyond tolerance "
                f"{policy.max_brier_regression:.4f}"
            )
            return _decision("BLOCK", reasons, policy)
        if delta < policy.min_brier_improvement:
            reasons.append(
                f"Brier improvement {delta:.4f} below decision margin "
                f"{policy.min_brier_improvement:.4f}"
            )
            return _decision("ABSTAIN", reasons, policy)
        reasons.append(f"Brier improved by {delta:.4f} with ECE within ceiling")
    else:
        reasons.append("no incumbent baseline; ECE within ceiling on adequate n")
    reasons.append("sealed regression set passed")
    return _decision("ADOPT", reasons, policy)


def _decision(decision: str, reasons: list[str], policy: GatePolicy) -> dict:
    return {
        "decision": decision,
        "reasons": reasons,
        "policy": asdict(policy),
        "policy_hash": policy.policy_hash(),
    }


@dataclass
class Certificate:
    subject: str
    evidence_label: str
    summary: dict
    gate: dict
    may_claim: list[str]
    may_not_claim: list[str]
    expires: str  # ISO date, e.g. "2027-01-31"
    item_set_id: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _claim_errors(claims: Sequence[str], evidence_label: str) -> list[str]:
    errors = []
    for claim in claims:
        lowered = claim.lower()
        for phrase in OVERCLAIM_PHRASES:
            if phrase in lowered:
                errors.append(f"overclaim phrase {phrase!r} in claim: {claim!r}")
        if evidence_label == "synthetic":
            for phrase in REAL_WORLD_PHRASES:
                if phrase in lowered:
                    errors.append(
                        f"synthetic evidence cannot support claim phrase {phrase!r}: {claim!r}"
                    )
    return errors


def validate_certificate(cert: Mapping) -> list[str]:
    """Return a list of validation errors; empty means structurally valid.

    Validation is structural and linguistic only. It cannot verify that
    the underlying items were honestly collected or labelled.
    """
    errors: list[str] = []
    if not str(cert.get("subject", "")).strip():
        errors.append("subject is required")
    label = cert.get("evidence_label")
    if label not in EVIDENCE_LABELS:
        errors.append(f"evidence_label must be one of {EVIDENCE_LABELS}, got {label!r}")
    gate = cert.get("gate") or {}
    if gate.get("decision") != "ADOPT":
        errors.append("only an ADOPT gate decision can be certificated")
    if not gate.get("policy_hash"):
        errors.append("gate policy_hash is required (pre-registered thresholds)")
    summary = cert.get("summary") or {}
    if not summary.get("n"):
        errors.append("summary.n must be positive")
    if summary.get("ece") is None or summary.get("brier") is None:
        errors.append("summary must carry ece and brier")
    may = cert.get("may_claim") or []
    may_not = cert.get("may_not_claim") or []
    if not may:
        errors.append("may_claim must be non-empty")
    if not may_not:
        errors.append("may_not_claim must be non-empty (bounded claims only)")
    errors.extend(_claim_errors(may, label or ""))
    expires = str(cert.get("expires", ""))
    parts = expires.split("-")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        errors.append("expires must be an ISO date (YYYY-MM-DD)")
    return errors


def issue_certificate(
    subject: str,
    evidence_label: str,
    summary: Mapping,
    gate: Mapping,
    may_claim: Sequence[str],
    may_not_claim: Sequence[str],
    expires: str,
    item_set_id: str = "",
    notes: Sequence[str] = (),
) -> dict:
    """Issue a bounded calibration certificate or raise ValueError."""
    cert = Certificate(
        subject=subject,
        evidence_label=evidence_label,
        summary=dict(summary),
        gate=dict(gate),
        may_claim=list(may_claim),
        may_not_claim=list(may_not_claim),
        expires=expires,
        item_set_id=item_set_id,
        notes=list(notes),
    ).to_dict()
    errors = validate_certificate(cert)
    if errors:
        raise ValueError("invalid certificate: " + "; ".join(errors))
    cert["certificate_hash"] = hashlib.sha256(
        json.dumps(cert, sort_keys=True, default=str).encode()
    ).hexdigest()
    return cert
