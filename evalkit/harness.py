"""Eval harness: golden + negative cases, sealed gate, replay, proposer.

This is the loop an agent runs before adopting a judge/harness change:

1. Golden cases must pass and negative (malformed-input) cases must be
   rejected at the typed boundary — a harness that cannot fail is not
   evidence.
2. A sealed manifest hash-locks the sealed case set; any drift between
   the manifest and the cases presented at gate time raises.
3. No-new-violation: a candidate may fix baseline violations but may
   not introduce new ones, even if its aggregate score improves.
4. Deterministic replay: a recorded run re-executes and must reproduce
   byte-identical outputs and hash; tampering is detected.
5. HL (hill-climb) proposer + sealed gate: the proposer tunes a
   confidence-acceptance threshold on *dev* records only — its API
   structurally cannot see sealed records — and adoption is decided by
   :func:`evalkit.verifiability.evaluate_gate` on the sealed set, where
   a confident-but-wrong accepted verdict is a sealed failure and
   blocks adoption regardless of dev improvement.

Synthetic records only in-repo. Nothing here calls a model or network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from .agent_runtime import (
    BoundaryError,
    JudgeRequest,
    TraceRecorder,
    canonical_json,
    content_hash,
    validate_judge_output,
)
from .judges import JudgeOutput
from .verifiability import GatePolicy, calibration_summary, evaluate_gate

__all__ = [
    "GoldenCase",
    "HarnessResult",
    "NegativeCase",
    "ReplayMismatch",
    "SealedManifest",
    "Violation",
    "assert_no_new_violations",
    "evaluate_threshold_candidate",
    "new_violations",
    "propose_threshold",
    "record_run",
    "replay_run",
    "run_harness",
    "run_negative_cases",
    "sealed_gate",
    "threshold_score",
]

JudgeFn = Callable[[str, str | None], Any]


class ReplayMismatch(RuntimeError):
    """A replayed run did not reproduce the recorded outputs/hash."""


@dataclass(frozen=True)
class GoldenCase:
    """A case with a known expected judge label (synthetic in-repo)."""

    id: str
    prompt: str
    expected_label: str
    reference: str | None = None
    min_confidence: float = 0.0
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Reuse the typed boundary: construction fails closed.
        JudgeRequest(id=self.id, prompt=self.prompt, reference=self.reference)
        if not isinstance(self.expected_label, str) or not self.expected_label.strip():
            raise BoundaryError("expected_label must be a non-empty string")
        if isinstance(self.min_confidence, bool) \
                or not isinstance(self.min_confidence, (int, float)) \
                or not 0.0 <= float(self.min_confidence) <= 1.0:
            raise BoundaryError("min_confidence must be in [0, 1]")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "expected_label": self.expected_label,
            "reference": self.reference,
            "min_confidence": float(self.min_confidence),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, raw: Mapping) -> "GoldenCase":
        if not isinstance(raw, Mapping):
            raise BoundaryError(f"golden case must be a mapping, got {raw!r}")
        unknown = set(raw) - {"id", "prompt", "expected_label", "reference",
                              "min_confidence", "tags"}
        if unknown:
            raise BoundaryError(f"golden case unknown field(s): {sorted(unknown)}")
        return cls(
            id=raw["id"], prompt=raw["prompt"],
            expected_label=raw["expected_label"],
            reference=raw.get("reference"),
            min_confidence=raw.get("min_confidence", 0.0),
            tags=tuple(raw.get("tags", ())),
        )


@dataclass(frozen=True)
class NegativeCase:
    """A malformed judge output that the boundary must reject."""

    id: str
    raw_output: Any
    reason: str = ""


@dataclass(frozen=True)
class Violation:
    case_id: str
    reason: str

    def to_dict(self) -> dict:
        return {"case_id": self.case_id, "reason": self.reason}


@dataclass(frozen=True)
class HarnessResult:
    passed_ids: tuple[str, ...]
    violations: tuple[Violation, ...]
    trace_hash: str

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def violation_ids(self) -> frozenset[str]:
        return frozenset(v.case_id for v in self.violations)

    def to_dict(self) -> dict:
        return {
            "passed_ids": list(self.passed_ids),
            "violations": [v.to_dict() for v in self.violations],
            "trace_hash": self.trace_hash,
        }


def _judge_fn(adapter: Any) -> JudgeFn:
    fn = adapter.judge if hasattr(adapter, "judge") else adapter
    if not callable(fn):
        raise BoundaryError("adapter must be callable or expose judge()")
    return fn


def _check_unique_ids(cases: Sequence[GoldenCase]) -> None:
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise BoundaryError(f"duplicate case id: {case.id!r}")
        seen.add(case.id)


def run_harness(
    cases: Sequence[GoldenCase],
    adapter: Any,
    *,
    trace: TraceRecorder | None = None,
) -> HarnessResult:
    """Run golden cases; wrong labels / low confidence / errors violate.

    A judge exception on a case is a violation for that case, not a
    harness crash — one bad case must not hide the rest of the report.
    Output order follows input order (deterministic).
    """
    _check_unique_ids(cases)
    judge = _judge_fn(adapter)
    recorder = trace if trace is not None else TraceRecorder()
    passed: list[str] = []
    violations: list[Violation] = []
    for case in cases:
        recorder.record("harness.case", case_id=case.id)
        try:
            output = validate_judge_output(judge(case.prompt, case.reference))
        except Exception as exc:  # judge/boundary failure = violation
            violations.append(
                Violation(case.id, f"judge error: {type(exc).__name__}: {exc}")
            )
            recorder.record("harness.violation", case_id=case.id,
                            error=type(exc).__name__)
            continue
        if output.label != case.expected_label:
            violations.append(Violation(
                case.id,
                f"label {output.label!r} != expected {case.expected_label!r}",
            ))
            recorder.record("harness.violation", case_id=case.id,
                            label=output.label)
        elif output.confidence < float(case.min_confidence):
            violations.append(Violation(
                case.id,
                f"confidence {output.confidence} < min {case.min_confidence}",
            ))
            recorder.record("harness.violation", case_id=case.id,
                            confidence=output.confidence)
        else:
            passed.append(case.id)
            recorder.record("harness.pass", case_id=case.id,
                            label=output.label, confidence=output.confidence)
    return HarnessResult(tuple(passed), tuple(violations), recorder.head_hash)


def run_negative_cases(cases: Sequence[NegativeCase]) -> HarnessResult:
    """Each negative case passes iff the boundary rejects its raw output."""
    recorder = TraceRecorder()
    passed: list[str] = []
    violations: list[Violation] = []
    for case in cases:
        recorder.record("harness.negative_case", case_id=case.id)
        try:
            validate_judge_output(case.raw_output)
        except BoundaryError:
            passed.append(case.id)
            recorder.record("harness.negative_rejected", case_id=case.id)
        else:
            violations.append(Violation(
                case.id, f"malformed output was accepted ({case.reason})"
            ))
            recorder.record("harness.violation", case_id=case.id)
    return HarnessResult(tuple(passed), tuple(violations), recorder.head_hash)


# ---------------------------------------------------------------------------
# Sealed manifest + no-new-violation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SealedManifest:
    """Hash-locked identity of a sealed case set (ids + expectations)."""

    case_ids: tuple[str, ...]
    manifest_hash: str

    @classmethod
    def from_cases(cls, cases: Sequence[GoldenCase]) -> "SealedManifest":
        _check_unique_ids(cases)
        payload = sorted((c.to_dict() for c in cases), key=lambda d: d["id"])
        return cls(
            case_ids=tuple(d["id"] for d in payload),
            manifest_hash=content_hash(payload),
        )

    def verify(self, cases: Sequence[GoldenCase]) -> None:
        """Raise BoundaryError if ``cases`` drifted from the manifest."""
        actual = SealedManifest.from_cases(cases)
        if actual.manifest_hash != self.manifest_hash:
            raise BoundaryError(
                "sealed manifest mismatch: case set drifted from the "
                f"hash-locked manifest (expected {self.manifest_hash[:12]}…, "
                f"got {actual.manifest_hash[:12]}…)"
            )


def new_violations(
    baseline: HarnessResult, candidate: HarnessResult
) -> tuple[Violation, ...]:
    """Candidate violations whose case id was clean in the baseline."""
    return tuple(
        v for v in candidate.violations if v.case_id not in baseline.violation_ids
    )


def assert_no_new_violations(
    baseline: HarnessResult, candidate: HarnessResult
) -> None:
    fresh = new_violations(baseline, candidate)
    if fresh:
        detail = "; ".join(f"{v.case_id}: {v.reason}" for v in fresh)
        raise BoundaryError(f"new violation(s) vs baseline: {detail}")


# ---------------------------------------------------------------------------
# Deterministic replay
# ---------------------------------------------------------------------------

_RECORD_VERSION = "replay-v1"


def _run_outputs(cases: Sequence[GoldenCase], adapter: Any) -> list[dict]:
    judge = _judge_fn(adapter)
    outputs = []
    for case in cases:
        output = validate_judge_output(judge(case.prompt, case.reference))
        outputs.append({
            "case_id": case.id,
            "label": output.label,
            "confidence": output.confidence,
        })
    return outputs


def record_run(cases: Sequence[GoldenCase], adapter: Any) -> dict:
    """Record a run as a JSON-able dict with a content hash."""
    _check_unique_ids(cases)
    record = {
        "version": _RECORD_VERSION,
        "cases": [c.to_dict() for c in cases],
        "outputs": _run_outputs(cases, adapter),
    }
    record["record_hash"] = content_hash(record)
    return record


def replay_run(record: Mapping, adapter: Any) -> dict:
    """Re-execute a recorded run; raise ReplayMismatch on any drift.

    The record hash is verified first (tamper detection), then outputs
    are recomputed from the recorded cases and compared exactly.
    """
    if not isinstance(record, Mapping):
        raise BoundaryError("record must be a mapping")
    if record.get("version") != _RECORD_VERSION:
        raise BoundaryError(f"unsupported record version: {record.get('version')!r}")
    body = {k: record[k] for k in ("version", "cases", "outputs") if k in record}
    if set(body) != {"version", "cases", "outputs"}:
        raise BoundaryError("record missing version/cases/outputs")
    if record.get("record_hash") != content_hash(body):
        raise ReplayMismatch("record hash mismatch: record was tampered with")
    cases = [GoldenCase.from_dict(c) for c in record["cases"]]
    outputs = _run_outputs(cases, adapter)
    if canonical_json(outputs) != canonical_json(record["outputs"]):
        raise ReplayMismatch(
            "replay outputs differ from recorded outputs "
            f"(recorded={record['outputs']!r} replayed={outputs!r})"
        )
    return {"ok": True, "n": len(cases), "record_hash": record["record_hash"]}


# ---------------------------------------------------------------------------
# HL proposer (dev only) + sealed gate
# ---------------------------------------------------------------------------

Record = tuple[float, bool]  # (judge confidence, judge correct)


def _validate_records(records: Iterable[Record], name: str) -> list[Record]:
    out: list[Record] = []
    for record in records:
        try:
            confidence, correct = record
        except (TypeError, ValueError) as exc:
            raise BoundaryError(f"{name} record must be (confidence, correct): {record!r}") from exc
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) \
                or not 0.0 <= float(confidence) <= 1.0:
            raise BoundaryError(f"{name} confidence must be in [0, 1]: {record!r}")
        if not isinstance(correct, bool):
            raise BoundaryError(f"{name} correct must be bool: {record!r}")
        out.append((float(confidence), correct))
    return out


def threshold_score(records: Sequence[Record], threshold: float) -> int:
    """Net accepted verdicts: +1 correct-accepted, -1 wrong-accepted.

    Abstentions (confidence below threshold) score 0: the proposer is
    rewarded for accepting correct verdicts and punished symmetrically
    for accepting wrong ones.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) \
            or not 0.0 <= float(threshold) <= 1.0:
        raise BoundaryError(f"threshold must be in [0, 1], got {threshold!r}")
    score = 0
    for confidence, correct in records:
        if confidence >= threshold:
            score += 1 if correct else -1
    return score


def propose_threshold(
    dev_records: Iterable[Record],
    *,
    start: float = 0.5,
    step: float = 0.05,
    max_steps: int = 100,
) -> dict:
    """Hill-climb the acceptance threshold on dev records only.

    Deterministic: neighbours are ``threshold ± step`` clipped to
    [0, 1], ties prefer the lower threshold (more coverage at equal
    score), and the climb stops at a local optimum or ``max_steps``.
    This function structurally cannot see sealed records.
    """
    records = _validate_records(dev_records, "dev")
    if not records:
        raise BoundaryError("dev_records must be non-empty (no evidence, no proposal)")
    if isinstance(step, bool) or not isinstance(step, (int, float)) \
            or not 0.0 < float(step) <= 1.0:
        raise BoundaryError(f"step must be in (0, 1], got {step!r}")
    threshold = round(float(start), 10)
    threshold_score(records, threshold)  # validates start range
    best = threshold_score(records, threshold)
    steps = 0
    current_step = float(step)
    while steps < max_steps:
        candidates = sorted({
            round(min(1.0, max(0.0, threshold - current_step)), 10),
            round(min(1.0, max(0.0, threshold + current_step)), 10),
        } - {threshold})
        improved = False
        for candidate in candidates:  # ascending: lower threshold wins ties
            score = threshold_score(records, candidate)
            if score > best:
                threshold, best, improved = candidate, score, True
                break
        steps += 1
        if improved:
            current_step = float(step)  # refine around the new point
        elif current_step < 0.4:
            # Plateau: thresholds between distinct confidence values all
            # score alike, so widen the step deterministically instead
            # of stopping at the first flat neighbourhood.
            current_step = round(current_step * 2, 10)
        else:
            break
    return {
        "threshold": threshold,
        "dev_score": best,
        "dev_n": len(records),
        "steps": steps,
        "evidence_label": "synthetic_or_dev_only",
    }


def sealed_gate(
    threshold: float,
    sealed_records: Iterable[Record],
    *,
    incumbent_records: Iterable[Record] | None = None,
    policy: GatePolicy | None = None,
) -> dict:
    """Adoption decision for a proposed threshold, on sealed records.

    A sealed failure is an accepted (confidence >= threshold) verdict
    that was wrong. Any sealed failure blocks via ``evaluate_gate``
    before averages are considered; thin sealed evidence abstains.
    """
    sealed = _validate_records(sealed_records, "sealed")
    threshold_score(sealed, threshold)  # validates threshold range
    failures = sum(1 for conf, correct in sealed if conf >= threshold and not correct)
    candidate = calibration_summary(sealed)
    incumbent = (
        calibration_summary(_validate_records(incumbent_records, "incumbent"))
        if incumbent_records is not None
        else None
    )
    decision = evaluate_gate(
        candidate, incumbent,
        sealed_failures=failures, sealed_total=len(sealed),
        policy=policy,
    )
    decision["threshold"] = float(threshold)
    decision["sealed_failures"] = failures
    decision["sealed_total"] = len(sealed)
    return decision


def evaluate_threshold_candidate(
    dev_records: Iterable[Record],
    sealed_records: Iterable[Record],
    *,
    incumbent_records: Iterable[Record] | None = None,
    policy: GatePolicy | None = None,
    start: float = 0.5,
    step: float = 0.05,
) -> dict:
    """Full loop: propose on dev, decide on sealed. Returns both halves."""
    proposal = propose_threshold(dev_records, start=start, step=step)
    decision = sealed_gate(
        proposal["threshold"], sealed_records,
        incumbent_records=incumbent_records, policy=policy,
    )
    return {"proposal": proposal, "gate": decision}
