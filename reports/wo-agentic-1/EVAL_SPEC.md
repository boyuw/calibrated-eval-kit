# EVAL_SPEC — wo-agentic-upgrade-1 (calibrated-eval-kit)

Pre-registered before implementation. Synthetic data only; no network,
no model calls, no credentials. Existing behavior preserved: no existing
module's semantics change; new capability is additive modules + exports.

## Baseline (verified 2026-12-31)
- Remote HEAD before: `a7ed7165265d740ae0485186d0b137bf8657a840`
  ("Add verifiability layer: calibration gate, abstention, bounded certificate").
- Local snapshot was pre-HEAD: missing `evalkit/verifiability.py`,
  `tests/test_verifiability.py`, `docs/a16z-upgrade-2026-12-24.md`, and
  README was 463 bytes short. Synced those 4 files byte-exact (sizes
  10579/5325/5534/9903) from remote before measuring.
- Tests before: **88 passed** (`pytest -q`, PYTHONPATH to user site-packages).

## Scope (additive)
1. `AGENTS.md` — repo operating contract for agents.
2. `evalkit/agent_runtime.py` — typed fail-closed boundaries
   (`validate_judge_output`, `JudgeRequest`), structured hash-chained
   trace (`TraceRecorder`), guardrails: budget, retry (bounded,
   deterministic backoff schedule, injected sleeper/clock), timeout
   deadline (injected clock), idempotency store, approval gate (mock),
   prompt/config versioning (`PromptTemplate`, `VersionedConfig` with
   content hashes). `run_judge_guarded` composes them around any adapter.
3. `evalkit/harness.py` — eval harness: golden cases + negative cases,
   sealed manifest (hash-locked case ids+expectations), no-new-violation
   comparison vs baseline violation set, deterministic replay
   (record -> JSON -> replay -> hash equality, tamper detection), and
   HL (hill-climb) proposer + sealed gate: proposer may tune a confidence
   threshold on dev cases only; adoption decided by sealed cases via
   existing `verifiability.evaluate_gate` (ADOPT/BLOCK/ABSTAIN).
4. Tests: `tests/test_agent_runtime.py`, `tests/test_harness.py`,
   `tests/test_negative_boundaries.py`.
5. README section + `evalkit/__init__.py` exports for new public names.
6. `reports/wo-agentic-1/RESUME.md` at the end.

Out of scope: real judge/model calls, network, persistence beyond
in-memory/JSON dicts, changing calibration math, merging to default.

## Acceptance gates (sealed; judge delta / no-new-violation)
- G1 Existing suite: all 88 pre-existing tests still pass, none edited.
- G2 New tests pass; total count reported exactly before/after.
- G3 Negative/fail-closed: bool/NaN/inf/out-of-range confidence, empty
  or non-str label, wrong types, duplicate idempotency key with different
  payload, budget exhaustion, timeout, approval denial, tampered replay,
  sealed-manifest mismatch — each raises/blocks, never silently passes.
- G4 Determinism: same inputs+seed -> identical trace hash and replay
  hash across two runs; retry backoff schedule is a pure function.
- G5 Golden harness: bundled synthetic golden cases pass; a deliberately
  wrong judge produces violations (harness can fail).
- G6 HL proposer: threshold tuned on dev only; sealed failure => BLOCK
  even if dev improves; thin sealed set => ABSTAIN (via evaluate_gate).
- G7 Size cap: total added lines 2000-5000 (counted in RESUME.md).
- G8 Delivery: branch `wo-agentic-upgrade-1` pushed via push-files,
  branch HEAD verified by list_commits on the branch; no merge.
- G9 403/429 from GitHub MCP: stop, no retry, report blocker.

## Risks / inherited debt (recorded, not blocking)
- `verifiability.py` is not exported from `evalkit/__init__.py` at HEAD;
  harness imports it by module path. Exporting it is a behavior-visible
  change left to owner (noted, not done silently — actually additive
  export is safe; decision recorded in RESUME).
- Existing `JudgeOutput` accepts bool confidence (bool is int subclass);
  strict boundary rejects it in the new layer only, preserving behavior.
