# Agent runtime & harness layer

Additive layer (wo-agentic-upgrade-1) that turns the kit from a
measurement library into a bounded agent loop around a judge — without
the kit ever calling a model. Spec: `reports/wo-agentic-1/EVAL_SPEC.md`.

## The loop

```python
from evalkit import (
    Budget, GoldenCase, GuardedJudge, JudgeRequest, MockJudge,
    RetryPolicy, SealedManifest, evaluate_threshold_candidate,
    record_run, replay_run, run_harness,
)

judge = GuardedJudge(
    MockJudge({"2+2?": ("correct", 0.9)}),   # caller-side adapter in prod
    budget=Budget(max_calls=100, max_cost_units=100.0),
    retry=RetryPolicy(max_attempts=3, base_delay=0.1),
    timeout_seconds=30.0,
)
verdict = judge.judge(JudgeRequest(id="r1", prompt="2+2?", reference="4"),
                      idempotency_key="run-42:r1")
print(judge.trace.head_hash)  # hash-chained structured trace
```

## Typed boundaries (`evalkit.agent_runtime`)
`validate_judge_output` accepts a `JudgeOutput` or a mapping with
exactly `label` / `confidence` / optional `rationale`. Bool, NaN/inf,
out-of-range confidence, empty labels, and unknown fields raise
`BoundaryError`. This is deliberately stricter than the legacy
`JudgeOutput` check (which accepts `True` as confidence 1.0, since
bool is an int subclass); legacy behavior is preserved and the strict
boundary is where malformed adapter output is caught.

## Guardrails
- **Budget** — hard caps on calls and abstract cost units, charged
  before each attempt (retries included); exhaustion blocks the call.
- **Retry** — bounded attempts, deterministic exponential schedule
  (`RetryPolicy.delays()` is pure), injected sleeper. Boundary errors
  are never retryable: a malformed verdict is a bug, not a transient.
- **Timeout** — cooperative `Deadline` over an injected clock, checked
  before/after each attempt. It cannot preempt a blocking adapter;
  that limit is stated, not hidden.
- **Idempotency** — same key + same payload replays the cached result
  without re-charging; same key + different payload raises
  `IdempotencyConflict`; failures are not cached. Process-local mock
  of the pattern, not a durable store.
- **Approval** — `ApprovalGate` defaults to deny; approval needs an
  explicit `True` or a pre-approved action. Truthy values do not pass.
- **Trace** — `TraceRecorder` appends structured events with a SHA-256
  hash chain over canonical JSON. Wall-clock readings are recorded
  separately and excluded from event hashes, so deterministic runs
  hash identically and tampering breaks `verify_trace_chain`.

## Prompt / config versioning
`PromptTemplate(name, version, template)` renders strictly (missing
or extra values raise; plain `{name}` placeholders only) and
`VersionedConfig(name, version, values)` requires canonical-JSON
values. Both expose `content_hash()` so a trace or replay record pins
exactly which prompt/config produced a verdict.

## Harness (`evalkit.harness`)
- **Golden cases** (`GoldenCase` + `run_harness`): wrong label, low
  confidence, or a judge exception is a per-case violation, never a
  harness crash that hides the rest of the report.
- **Negative cases** (`NegativeCase` + `run_negative_cases`):
  malformed outputs that must be rejected at the boundary.
- **Sealed manifest** (`SealedManifest`): hash-locks sealed case ids
  and expectations; drift at gate time raises.
- **No-new-violation** (`new_violations` /
  `assert_no_new_violations`): a candidate may fix baseline
  violations but introduces none, even if aggregates improve.
- **Deterministic replay** (`record_run` / `replay_run`): records are
  content-hashed; replay verifies the hash (tamper detection), then
  re-executes and requires byte-identical outputs.
- **HL proposer + sealed gate** (`propose_threshold`,
  `sealed_gate`, `evaluate_threshold_candidate`): a hill-climb tunes
  the confidence-acceptance threshold on dev records only — its API
  cannot see sealed records — maximizing net accepted verdicts
  (+1 correct-accepted, −1 wrong-accepted, 0 abstain; ties prefer the
  lower threshold). Adoption is decided on sealed records through
  `verifiability.evaluate_gate`: an accepted-but-wrong sealed verdict
  is a sealed failure and blocks adoption before averages are
  considered; thin sealed evidence abstains.

## What this layer does not do
No model calls, no network, no credentials, no durable storage, no
claim that a passing harness certifies real-world behavior. Evidence
labels and bounded claims remain the job of `evalkit.verifiability`.
