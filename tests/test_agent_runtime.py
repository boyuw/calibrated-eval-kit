"""Guardrails, trace, versioning, and the guarded-judge composition."""

import pytest

from evalkit.agent_runtime import (
    ApprovalDenied,
    ApprovalGate,
    BoundaryError,
    Budget,
    BudgetExceeded,
    Deadline,
    GuardedJudge,
    GuardrailError,
    IdempotencyConflict,
    IdempotencyStore,
    JudgeRequest,
    JudgeTimeout,
    PromptTemplate,
    RetryPolicy,
    TraceRecorder,
    VersionedConfig,
    verify_trace_chain,
)
from evalkit.judges import JudgeOutput, MockJudge

REQ = JudgeRequest(id="r1", prompt="2+2?", reference="4")


def ok_judge(prompt, reference):
    return JudgeOutput(label="correct", confidence=0.9)


# -- prompt / config versioning -------------------------------------------

def test_prompt_render_and_hash_stable():
    t = PromptTemplate("judge", "v1", "Q: {q}\nRef: {ref}")
    assert t.placeholders == ("q", "ref")
    assert t.render(q="2+2?", ref="4") == "Q: 2+2?\nRef: 4"
    assert t.content_hash() == PromptTemplate("judge", "v1", "Q: {q}\nRef: {ref}").content_hash()
    assert t.content_hash() != PromptTemplate("judge", "v2", "Q: {q}\nRef: {ref}").content_hash()


@pytest.mark.parametrize("values", [{"q": "x"}, {"q": "x", "ref": "y", "extra": "z"},
                                    {"q": 1, "ref": "y"}])
def test_prompt_render_fails_closed(values):
    t = PromptTemplate("judge", "v1", "Q: {q} Ref: {ref}")
    with pytest.raises(BoundaryError):
        t.render(**values)


def test_prompt_rejects_attribute_placeholder():
    with pytest.raises(BoundaryError):
        _ = PromptTemplate("j", "v1", "{x.y}").placeholders


def test_config_hash_roundtrip_and_rejects_nan():
    c = VersionedConfig("gate", "v1", {"max_ece": 0.1, "min_items": 50})
    assert VersionedConfig.from_dict(c.to_dict()).content_hash() == c.content_hash()
    with pytest.raises(BoundaryError):
        VersionedConfig("gate", "v1", {"x": float("nan")})
    with pytest.raises(BoundaryError):
        VersionedConfig.from_dict({"name": "g", "version": "v1"})


# -- trace -----------------------------------------------------------------

def test_trace_hash_chain_and_determinism():
    def build():
        tr = TraceRecorder()
        tr.record("a", x=1)
        tr.record("b", y=[1, 2])
        return tr

    one, two = build(), build()
    assert one.head_hash == two.head_hash  # no wall clock in the hash
    assert one.verify() and verify_trace_chain(one.events)
    assert len(one.to_jsonl().splitlines()) == 2


def test_trace_tamper_detected():
    tr = TraceRecorder()
    tr.record("a", x=1)
    event = tr.events[0]
    from dataclasses import replace
    forged = replace(event, payload={"x": 999})
    assert not verify_trace_chain([forged])


def test_trace_rejects_non_json_payload():
    with pytest.raises(BoundaryError):
        TraceRecorder().record("a", x=object())


# -- budget / retry / deadline ---------------------------------------------

def test_budget_caps_calls_and_cost():
    b = Budget(max_calls=2, max_cost_units=3.0)
    b.charge(1.5)
    b.charge(1.5)
    assert b.calls_remaining == 0
    with pytest.raises(BudgetExceeded):
        b.charge(0.0)
    b2 = Budget(max_calls=10, max_cost_units=1.0)
    with pytest.raises(BudgetExceeded):
        b2.charge(1.01)


def test_retry_schedule_is_pure_and_capped():
    p = RetryPolicy(max_attempts=5, base_delay=0.1, multiplier=2.0, max_delay=0.5)
    assert p.delays() == (0.1, 0.2, 0.4, 0.5)
    assert RetryPolicy(max_attempts=1).delays() == ()
    with pytest.raises(BoundaryError):
        RetryPolicy(retryable=(BoundaryError,))
    with pytest.raises(BoundaryError):
        RetryPolicy(multiplier=0.5)


def test_deadline_with_injected_clock():
    now = [100.0]
    d = Deadline(5.0, clock=lambda: now[0])
    d.check()
    now[0] += 5.1
    with pytest.raises(JudgeTimeout):
        d.check("after attempt")


# -- idempotency / approval -------------------------------------------------

def test_idempotency_replays_and_conflicts():
    store = IdempotencyStore()
    calls = []
    fn = lambda: calls.append(1) or "result"  # noqa: E731
    assert store.execute("k", "h1", fn) == "result"
    assert store.execute("k", "h1", fn) == "result"
    assert len(calls) == 1 and len(store) == 1
    with pytest.raises(IdempotencyConflict):
        store.execute("k", "different", fn)


def test_idempotency_does_not_cache_failures():
    store = IdempotencyStore()
    with pytest.raises(ConnectionError):
        store.execute("k", "h", lambda: (_ for _ in ()).throw(ConnectionError()))
    assert "k" not in store
    assert store.execute("k", "h", lambda: 42) == 42


def test_approval_default_deny_and_explicit_true():
    with pytest.raises(ApprovalDenied):
        ApprovalGate().require("judge")
    with pytest.raises(ApprovalDenied):  # truthy is not approval
        ApprovalGate(approver=lambda a, d: "yes").require("judge")
    ApprovalGate(approver=lambda a, d: True).require("judge")
    ApprovalGate(pre_approved=frozenset({"judge"})).require("judge")


# -- guarded judge -----------------------------------------------------------

def test_guarded_judge_happy_path_and_trace():
    gj = GuardedJudge(MockJudge({"2+2?": ("correct", 0.9)}), budget=Budget(5))
    out = gj.judge(REQ)
    assert out == JudgeOutput(label="correct", confidence=0.9)
    assert gj.budget.calls_used == 1
    assert gj.trace.verify()
    kinds = [e.kind for e in gj.trace.events]
    assert kinds == ["judge.attempt", "judge.result"]


def test_guarded_judge_retries_then_succeeds():
    attempts = {"n": 0}
    sleeps = []

    def flaky(prompt, reference):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("transient")
        return {"label": "correct", "confidence": 0.8}

    gj = GuardedJudge(flaky, retry=RetryPolicy(max_attempts=3, base_delay=0.1),
                      sleeper=sleeps.append, budget=Budget(10))
    assert gj.judge(REQ).confidence == 0.8
    assert attempts["n"] == 3
    assert sleeps == [0.1, 0.2]  # deterministic schedule, injected sleeper
    assert gj.budget.calls_used == 3  # every attempt is charged


def test_guarded_judge_retry_exhaustion_raises():
    def always_down(prompt, reference):
        raise ConnectionError("down")

    gj = GuardedJudge(always_down, retry=RetryPolicy(max_attempts=2))
    with pytest.raises(ConnectionError):
        gj.judge(REQ)


def test_guarded_judge_never_retries_boundary_error():
    calls = {"n": 0}

    def malformed(prompt, reference):
        calls["n"] += 1
        return {"label": "correct", "confidence": 1.5}

    gj = GuardedJudge(malformed, retry=RetryPolicy(max_attempts=3))
    with pytest.raises(BoundaryError):
        gj.judge(REQ)
    assert calls["n"] == 1


def test_guarded_judge_budget_blocks_before_call():
    calls = {"n": 0}

    def counting(prompt, reference):
        calls["n"] += 1
        return ok_judge(prompt, reference)

    gj = GuardedJudge(counting, budget=Budget(max_calls=0))
    with pytest.raises(BudgetExceeded):
        gj.judge(REQ)
    assert calls["n"] == 0  # blocked before spending


def test_guarded_judge_timeout_cooperative():
    now = [0.0]

    def slow(prompt, reference):
        now[0] += 10.0  # adapter "takes" 10s on the injected clock
        return ok_judge(prompt, reference)

    gj = GuardedJudge(slow, timeout_seconds=5.0, clock=lambda: now[0])
    with pytest.raises(JudgeTimeout):
        gj.judge(REQ)


def test_guarded_judge_approval_required():
    gj = GuardedJudge(ok_judge)  # no gate configured => deny
    with pytest.raises(ApprovalDenied):
        gj.judge(REQ, require_approval=True)
    gj2 = GuardedJudge(ok_judge, approval=ApprovalGate(
        pre_approved=frozenset({"judge"})))
    assert gj2.judge(REQ, require_approval=True).label == "correct"


def test_guarded_judge_idempotent_replay_charges_once():
    gj = GuardedJudge(ok_judge, budget=Budget(5),
                      idempotency=IdempotencyStore())
    first = gj.judge(REQ, idempotency_key="k1")
    second = gj.judge(REQ, idempotency_key="k1")
    assert first == second
    assert gj.budget.calls_used == 1
    other = JudgeRequest(id="r2", prompt="3+3?", reference="6")
    with pytest.raises(IdempotencyConflict):
        gj.judge(other, idempotency_key="k1")


def test_guarded_judge_key_without_store_is_error():
    with pytest.raises(GuardrailError):
        GuardedJudge(ok_judge).judge(REQ, idempotency_key="k")


def test_guarded_judge_deterministic_trace_hash():
    def run():
        gj = GuardedJudge(ok_judge, budget=Budget(5),
                          prompt_template=PromptTemplate("j", "v1", "{q}"),
                          config=VersionedConfig("c", "v1", {"a": 1}))
        gj.judge(REQ)
        return gj.trace.head_hash

    assert run() == run()
