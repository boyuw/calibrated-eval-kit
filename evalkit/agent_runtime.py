"""Agent runtime layer: typed boundaries, trace, guardrails, versioning.

Additive layer over the judge contract in :mod:`evalkit.judges`. The kit
still never calls a model: a caller supplies an adapter, and this module
wraps it with fail-closed validation and operational guardrails so an
agent loop around a judge is bounded, auditable, and replayable.

Design rules:
- Fail closed. Bool-as-number, NaN/inf, empty labels, unknown fields,
  budget exhaustion, timeout, and approval denial raise; nothing
  soft-passes and no missing value is fabricated.
- Deterministic by default. Clocks and sleepers are injected; the trace
  uses a logical sequence unless a clock is supplied, and hashes are
  over canonical JSON, so identical runs hash identically.
- Cooperative timeout. A deadline is checked before/after each attempt;
  it cannot preempt a blocking adapter call (documented, not hidden).
- Retry is bounded and pure: the backoff schedule is a function of the
  policy alone, and validation errors are never retried.
"""

from __future__ import annotations

import hashlib
import json
import math
import string
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .judges import JudgeOutput

__all__ = [
    "ApprovalDenied",
    "ApprovalGate",
    "BoundaryError",
    "Budget",
    "BudgetExceeded",
    "Deadline",
    "GuardedJudge",
    "GuardrailError",
    "IdempotencyConflict",
    "IdempotencyStore",
    "JudgeRequest",
    "JudgeTimeout",
    "PromptTemplate",
    "RetryPolicy",
    "TraceEvent",
    "TraceRecorder",
    "VersionedConfig",
    "canonical_json",
    "content_hash",
    "validate_confidence",
    "validate_judge_output",
    "validate_label",
    "verify_trace_chain",
]


class BoundaryError(ValueError):
    """Input crossed a typed boundary in an invalid shape."""


class GuardrailError(RuntimeError):
    """A runtime guardrail blocked execution."""


class BudgetExceeded(GuardrailError):
    """Call or cost budget exhausted; the call was not made."""


class JudgeTimeout(GuardrailError):
    """Cooperative deadline exceeded before/after an attempt."""


class ApprovalDenied(GuardrailError):
    """Approval gate did not explicitly approve the action."""


class IdempotencyConflict(GuardrailError):
    """An idempotency key was reused with a different payload."""


def canonical_json(value: Any) -> str:
    """Canonical JSON: sorted keys, no NaN/inf, no incidental spacing."""
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise BoundaryError(f"value is not canonical-JSON serializable: {exc}") from exc


def content_hash(value: Any) -> str:
    """SHA-256 of the canonical JSON encoding of ``value``."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Typed boundaries (fail closed)
# ---------------------------------------------------------------------------

def validate_confidence(value: Any) -> float:
    """Return ``value`` as a float confidence, or raise BoundaryError.

    Stricter than the legacy ``JudgeOutput`` check: ``bool`` is rejected
    even though it is an ``int`` subclass, and NaN/inf are rejected
    explicitly rather than by range-comparison accident.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BoundaryError(f"confidence must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise BoundaryError(f"confidence must be finite and in [0, 1], got {value!r}")
    return result


def validate_label(value: Any) -> str:
    """Return a non-empty stripped label, or raise BoundaryError."""
    if not isinstance(value, str) or not value.strip():
        raise BoundaryError(f"label must be a non-empty string, got {value!r}")
    return value.strip()


_JUDGE_OUTPUT_KEYS = frozenset({"label", "confidence", "rationale"})


def validate_judge_output(raw: Any) -> JudgeOutput:
    """Validate an untrusted judge verdict into a :class:`JudgeOutput`.

    Accepts a ``JudgeOutput`` or a mapping with exactly the known keys
    (``label``, ``confidence``, optional ``rationale``). Unknown keys,
    missing keys, wrong types, and out-of-range confidence all raise:
    an adapter that changes shape must fail loudly, not be coerced.
    """
    if isinstance(raw, JudgeOutput):
        return JudgeOutput(
            label=validate_label(raw.label),
            confidence=validate_confidence(raw.confidence),
            rationale=_validate_rationale(raw.rationale),
        )
    if not isinstance(raw, Mapping):
        raise BoundaryError(f"judge output must be JudgeOutput or mapping, got {raw!r}")
    keys = set(raw.keys())
    unknown = keys - _JUDGE_OUTPUT_KEYS
    if unknown:
        raise BoundaryError(f"judge output has unknown field(s): {sorted(unknown)}")
    missing = {"label", "confidence"} - keys
    if missing:
        raise BoundaryError(f"judge output missing field(s): {sorted(missing)}")
    return JudgeOutput(
        label=validate_label(raw["label"]),
        confidence=validate_confidence(raw["confidence"]),
        rationale=_validate_rationale(raw.get("rationale")),
    )


def _validate_rationale(value: Any) -> str | None:
    if value is None or isinstance(value, str):
        return value
    raise BoundaryError(f"rationale must be a string or None, got {value!r}")


@dataclass(frozen=True)
class JudgeRequest:
    """One typed judging request. Construction validates (fail closed)."""

    id: str
    prompt: str
    reference: str | None = None
    human_label: str | None = None
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise BoundaryError(f"request id must be a non-empty string, got {self.id!r}")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise BoundaryError("request prompt must be a non-empty string")
        if self.reference is not None and not isinstance(self.reference, str):
            raise BoundaryError(f"reference must be a string or None, got {self.reference!r}")
        if self.human_label is not None:
            validate_label(self.human_label)
        if isinstance(self.tags, str) or not all(
            isinstance(t, str) and t.strip() for t in self.tags
        ):
            raise BoundaryError(f"tags must be non-empty strings, got {self.tags!r}")
        object.__setattr__(self, "tags", tuple(self.tags))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "reference": self.reference,
            "human_label": self.human_label,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, raw: Mapping) -> "JudgeRequest":
        if not isinstance(raw, Mapping):
            raise BoundaryError(f"request must be a mapping, got {raw!r}")
        unknown = set(raw) - {"id", "prompt", "reference", "human_label", "tags"}
        if unknown:
            raise BoundaryError(f"request has unknown field(s): {sorted(unknown)}")
        if "id" not in raw or "prompt" not in raw:
            raise BoundaryError("request requires id and prompt")
        return cls(
            id=raw["id"],
            prompt=raw["prompt"],
            reference=raw.get("reference"),
            human_label=raw.get("human_label"),
            tags=tuple(raw.get("tags", ())),
        )

    def payload_hash(self) -> str:
        return content_hash(self.to_dict())


# ---------------------------------------------------------------------------
# Prompt / config versioning
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PromptTemplate:
    """A named, versioned prompt template with strict rendering.

    Rendering fails closed: a missing placeholder value or an unexpected
    extra value raises instead of silently producing a malformed prompt.
    The content hash pins (name, version, template) for traces/replay.
    """

    name: str
    version: str
    template: str

    def __post_init__(self) -> None:
        for field_name in ("name", "version", "template"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise BoundaryError(f"prompt {field_name} must be a non-empty string")

    @property
    def placeholders(self) -> tuple[str, ...]:
        names = []
        for _, field_name, _, _ in string.Formatter().parse(self.template):
            if field_name is not None:
                if not field_name.isidentifier():
                    raise BoundaryError(
                        f"unsupported placeholder {field_name!r}: plain names only"
                    )
                names.append(field_name)
        return tuple(dict.fromkeys(names))

    def render(self, **values: Any) -> str:
        expected = set(self.placeholders)
        provided = set(values)
        if provided != expected:
            raise BoundaryError(
                f"prompt values mismatch: missing={sorted(expected - provided)} "
                f"extra={sorted(provided - expected)}"
            )
        for key, value in values.items():
            if not isinstance(value, str):
                raise BoundaryError(f"prompt value {key!r} must be a string")
        return self.template.format(**values)

    def content_hash(self) -> str:
        return content_hash(
            {"name": self.name, "version": self.version, "template": self.template}
        )

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "template": self.template}


@dataclass(frozen=True)
class VersionedConfig:
    """A named, versioned, hash-pinned configuration mapping.

    Values must be canonical-JSON serializable (no NaN, no arbitrary
    objects): a config that cannot be hashed cannot be replayed, so it
    is rejected at construction.
    """

    name: str
    version: str
    values: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("name", "version"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise BoundaryError(f"config {field_name} must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise BoundaryError("config values must be a mapping")
        frozen = json.loads(canonical_json(dict(self.values)))
        object.__setattr__(self, "values", frozen)

    def content_hash(self) -> str:
        return content_hash(
            {"name": self.name, "version": self.version, "values": self.values}
        )

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "values": dict(self.values)}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "VersionedConfig":
        if not isinstance(raw, Mapping) or set(raw) != {"name", "version", "values"}:
            raise BoundaryError("config dict must have exactly name/version/values")
        return cls(name=raw["name"], version=raw["version"], values=raw["values"])


# ---------------------------------------------------------------------------
# Structured trace (hash-chained)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TraceEvent:
    seq: int
    kind: str
    payload: Mapping[str, Any]
    prev_hash: str
    event_hash: str
    at: float | None = None  # injected-clock reading; None = logical only

    def to_dict(self) -> dict:
        return {
            "seq": self.seq,
            "kind": self.kind,
            "payload": dict(self.payload),
            "prev_hash": self.prev_hash,
            "event_hash": self.event_hash,
            "at": self.at,
        }


def _event_hash(seq: int, kind: str, payload: Mapping, prev_hash: str) -> str:
    # `at` is deliberately excluded: wall-clock readings must not change
    # the identity of an otherwise identical deterministic run.
    return content_hash(
        {"seq": seq, "kind": kind, "payload": dict(payload), "prev_hash": prev_hash}
    )


class TraceRecorder:
    """Append-only structured trace with a hash chain over events."""

    GENESIS = "0" * 64

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock
        self._events: list[TraceEvent] = []

    def record(self, kind: str, **payload: Any) -> TraceEvent:
        if not isinstance(kind, str) or not kind.strip():
            raise BoundaryError(f"trace kind must be a non-empty string, got {kind!r}")
        # Validate payload is canonical-JSON before it enters the chain.
        clean = json.loads(canonical_json(payload))
        seq = len(self._events)
        prev = self._events[-1].event_hash if self._events else self.GENESIS
        event = TraceEvent(
            seq=seq,
            kind=kind,
            payload=clean,
            prev_hash=prev,
            event_hash=_event_hash(seq, kind, clean, prev),
            at=self._clock() if self._clock is not None else None,
        )
        self._events.append(event)
        return event

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        return tuple(self._events)

    @property
    def head_hash(self) -> str:
        return self._events[-1].event_hash if self._events else self.GENESIS

    def to_jsonl(self) -> str:
        return "\n".join(canonical_json(e.to_dict()) for e in self._events)

    def verify(self) -> bool:
        return verify_trace_chain(self._events)


def verify_trace_chain(events: Sequence[TraceEvent]) -> bool:
    """True iff sequence, linkage, and every event hash check out."""
    prev = TraceRecorder.GENESIS
    for index, event in enumerate(events):
        if event.seq != index or event.prev_hash != prev:
            return False
        if event.event_hash != _event_hash(event.seq, event.kind, event.payload, prev):
            return False
        prev = event.event_hash
    return True


# ---------------------------------------------------------------------------
# Guardrails: budget, retry, deadline, idempotency, approval
# ---------------------------------------------------------------------------

class Budget:
    """Hard cap on calls and abstract cost units. Checked before spending."""

    def __init__(self, max_calls: int, max_cost_units: float | None = None) -> None:
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 0:
            raise BoundaryError(f"max_calls must be a non-negative int, got {max_calls!r}")
        if max_cost_units is not None and (
            isinstance(max_cost_units, bool)
            or not isinstance(max_cost_units, (int, float))
            or not math.isfinite(max_cost_units)
            or max_cost_units < 0
        ):
            raise BoundaryError(f"max_cost_units must be finite and >= 0, got {max_cost_units!r}")
        self.max_calls = max_calls
        self.max_cost_units = None if max_cost_units is None else float(max_cost_units)
        self.calls_used = 0
        self.cost_used = 0.0

    def charge(self, cost_units: float = 1.0) -> None:
        if (
            isinstance(cost_units, bool)
            or not isinstance(cost_units, (int, float))
            or not math.isfinite(cost_units)
            or cost_units < 0
        ):
            raise BoundaryError(f"cost_units must be finite and >= 0, got {cost_units!r}")
        if self.calls_used + 1 > self.max_calls:
            raise BudgetExceeded(
                f"call budget exhausted: {self.calls_used}/{self.max_calls}"
            )
        if (
            self.max_cost_units is not None
            and self.cost_used + float(cost_units) > self.max_cost_units
        ):
            raise BudgetExceeded(
                f"cost budget exhausted: {self.cost_used}+{cost_units} "
                f"> {self.max_cost_units}"
            )
        self.calls_used += 1
        self.cost_used += float(cost_units)

    @property
    def calls_remaining(self) -> int:
        return self.max_calls - self.calls_used


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retry with a deterministic exponential backoff schedule."""

    max_attempts: int = 3
    base_delay: float = 0.1
    multiplier: float = 2.0
    max_delay: float = 5.0
    retryable: tuple[type[BaseException], ...] = (ConnectionError, TimeoutError)

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) \
                or self.max_attempts < 1:
            raise BoundaryError("max_attempts must be an int >= 1")
        for name in ("base_delay", "multiplier", "max_delay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value < 0:
                raise BoundaryError(f"{name} must be finite and >= 0")
        if self.multiplier < 1.0:
            raise BoundaryError("multiplier must be >= 1 (backoff never shrinks)")
        if not self.retryable or not all(
            isinstance(t, type) and issubclass(t, BaseException) for t in self.retryable
        ):
            raise BoundaryError("retryable must be a non-empty tuple of exception types")
        if any(issubclass(t, BoundaryError) for t in self.retryable):
            raise BoundaryError("boundary errors are never retryable (fail closed)")

    def delays(self) -> tuple[float, ...]:
        """Pure schedule: delay before attempt 2, 3, ... (length attempts-1)."""
        schedule = []
        delay = float(self.base_delay)
        for _ in range(self.max_attempts - 1):
            schedule.append(min(delay, float(self.max_delay)))
            delay *= float(self.multiplier)
        return tuple(schedule)

    def is_retryable(self, exc: BaseException) -> bool:
        return isinstance(exc, self.retryable) and not isinstance(exc, BoundaryError)


class Deadline:
    """Cooperative timeout over an injected monotonic clock."""

    def __init__(
        self,
        timeout_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(timeout_seconds, bool) \
                or not isinstance(timeout_seconds, (int, float)) \
                or not math.isfinite(timeout_seconds) or timeout_seconds < 0:
            raise BoundaryError(f"timeout_seconds must be finite and >= 0, got {timeout_seconds!r}")
        self.timeout_seconds = float(timeout_seconds)
        self._clock = clock
        self._start = clock()

    def elapsed(self) -> float:
        return self._clock() - self._start

    def check(self, where: str = "") -> None:
        if self.elapsed() > self.timeout_seconds:
            raise JudgeTimeout(
                f"deadline exceeded{(' ' + where) if where else ''}: "
                f"{self.elapsed():.3f}s > {self.timeout_seconds:.3f}s"
            )


class IdempotencyStore:
    """In-memory idempotency: same key+payload replays, conflict raises.

    Only successful results are cached; a failed call may be retried
    under the same key. This is a process-local mock of the pattern,
    not a durable store.
    """

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, Any]] = {}

    def execute(self, key: str, payload_hash: str, fn: Callable[[], Any]) -> Any:
        if not isinstance(key, str) or not key.strip():
            raise BoundaryError("idempotency key must be a non-empty string")
        if key in self._entries:
            stored_hash, result = self._entries[key]
            if stored_hash != payload_hash:
                raise IdempotencyConflict(
                    f"idempotency key {key!r} reused with a different payload"
                )
            return result
        result = fn()
        self._entries[key] = (payload_hash, result)
        return result

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)


class ApprovalGate:
    """Mock human-approval gate. Default is deny.

    Approval requires an explicit ``True`` from the approver callable or
    membership in the pre-approved action set. Truthy non-bool returns
    do not approve (fail closed).
    """

    def __init__(
        self,
        approver: Callable[[str, Mapping], Any] | None = None,
        pre_approved: frozenset[str] = frozenset(),
    ) -> None:
        self._approver = approver
        self._pre_approved = frozenset(pre_approved)

    def require(self, action: str, detail: Mapping | None = None) -> None:
        if not isinstance(action, str) or not action.strip():
            raise BoundaryError("approval action must be a non-empty string")
        if action in self._pre_approved:
            return
        if self._approver is not None and self._approver(action, detail or {}) is True:
            return
        raise ApprovalDenied(f"action {action!r} was not approved")


# ---------------------------------------------------------------------------
# Guarded judge composition
# ---------------------------------------------------------------------------

class GuardedJudge:
    """Wrap any judge adapter with validation + guardrails + trace.

    ``adapter`` is an object with ``judge(prompt, reference)`` or a plain
    callable with that signature (same contract as ``judge_items``).
    Every attempt charges the budget; retries follow the policy schedule
    through the injected ``sleeper`` (default: no real sleeping in tests
    is the caller's choice — pass ``time.sleep`` in production loops).
    """

    def __init__(
        self,
        adapter: Any,
        *,
        budget: Budget | None = None,
        retry: RetryPolicy | None = None,
        timeout_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = lambda _s: None,
        approval: ApprovalGate | None = None,
        idempotency: IdempotencyStore | None = None,
        trace: TraceRecorder | None = None,
        prompt_template: PromptTemplate | None = None,
        config: VersionedConfig | None = None,
    ) -> None:
        self._judge_fn = adapter.judge if hasattr(adapter, "judge") else adapter
        if not callable(self._judge_fn):
            raise BoundaryError("adapter must be callable or expose judge()")
        self.budget = budget
        self.retry = retry or RetryPolicy(max_attempts=1)
        self.timeout_seconds = timeout_seconds
        self._clock = clock
        self._sleeper = sleeper
        self.approval = approval
        self.idempotency = idempotency
        self.trace = trace if trace is not None else TraceRecorder()
        self.prompt_template = prompt_template
        self.config = config

    def _call_once(self, request: JudgeRequest, deadline: Deadline | None) -> JudgeOutput:
        if deadline is not None:
            deadline.check("before attempt")
        raw = self._judge_fn(request.prompt, request.reference)
        if deadline is not None:
            deadline.check("after attempt")
        return validate_judge_output(raw)

    def judge(
        self,
        request: JudgeRequest,
        *,
        idempotency_key: str | None = None,
        cost_units: float = 1.0,
        require_approval: bool = False,
        approval_action: str = "judge",
    ) -> JudgeOutput:
        if not isinstance(request, JudgeRequest):
            raise BoundaryError(f"request must be JudgeRequest, got {request!r}")

        def run() -> JudgeOutput:
            if require_approval:
                gate = self.approval or ApprovalGate()  # no gate = deny
                gate.require(approval_action, {"request_id": request.id})
                self.trace.record("approval.granted", action=approval_action,
                                  request_id=request.id)
            deadline = (
                Deadline(self.timeout_seconds, clock=self._clock)
                if self.timeout_seconds is not None
                else None
            )
            delays = self.retry.delays()
            attempt = 0
            while True:
                attempt += 1
                if self.budget is not None:
                    self.budget.charge(cost_units)
                self.trace.record(
                    "judge.attempt", request_id=request.id, attempt=attempt,
                    prompt_hash=self.prompt_template.content_hash()
                    if self.prompt_template else None,
                    config_hash=self.config.content_hash() if self.config else None,
                )
                try:
                    output = self._call_once(request, deadline)
                except Exception as exc:
                    self.trace.record(
                        "judge.error", request_id=request.id, attempt=attempt,
                        error=type(exc).__name__,
                    )
                    if attempt <= len(delays) and self.retry.is_retryable(exc):
                        self.trace.record(
                            "judge.retry", request_id=request.id,
                            attempt=attempt, delay=delays[attempt - 1],
                        )
                        self._sleeper(delays[attempt - 1])
                        continue
                    raise
                self.trace.record(
                    "judge.result", request_id=request.id, attempt=attempt,
                    label=output.label, confidence=output.confidence,
                )
                return output

        if idempotency_key is not None:
            if self.idempotency is None:
                raise GuardrailError(
                    "idempotency_key supplied but no IdempotencyStore configured"
                )
            replayed = idempotency_key in self.idempotency
            result = self.idempotency.execute(
                idempotency_key, request.payload_hash(), run
            )
            if replayed:
                self.trace.record("judge.idempotent_replay",
                                  request_id=request.id, key=idempotency_key)
            return result
        return run()
