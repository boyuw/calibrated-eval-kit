# AGENTS.md — calibrated-eval-kit

Operating contract for AI agents (and humans) working in this repo.

## What this repo is
A dependency-free (stdlib-only, Python 3.11+) toolkit for evaluating LLM /
agent outputs with calibrated judges. It measures and gates; it never
calls a model, fetches data, or holds credentials. Keep it that way:
any network/model integration belongs in a caller-side adapter, not here.

## Layout
- `evalkit/calibration.py` agreement, kappa, weighted kappa, ECE, Brier.
- `evalkit/bootstrap.py` seeded percentile-bootstrap intervals.
- `evalkit/data.py` JSONL item loading/validation (`Item`).
- `evalkit/judges.py` judge-adapter contract (`JudgeOutput`, `MockJudge`).
- `evalkit/slices.py`, `evalkit/splits.py`, `evalkit/export.py`,
  `evalkit/trajectory.py` per-slice reports, leakage-safe splits,
  reliability export, trajectory scoring.
- `evalkit/verifiability.py` calibration summary, ADOPT/BLOCK/ABSTAIN
  gate, bounded certificate. Sealed failure blocks; thin evidence
  abstains; synthetic evidence never supports real-world claims.
- `evalkit/agent_runtime.py` typed fail-closed boundaries, structured
  hash-chained trace, guardrails (budget / retry / timeout / idempotency
  / approval), prompt & config versioning.
- `evalkit/harness.py` golden + negative harness, sealed manifest,
  no-new-violation check, deterministic replay, hill-climb proposer
  whose adoption is decided only by the sealed gate.
- `tests/` pytest suite; `reports/wo-*/` work-order spec + resume.

## Rules
1. **Spec first.** Non-trivial work starts with a pre-registered spec
   (`reports/<wo>/EVAL_SPEC.md`): baseline, scope, acceptance gates,
   stopping points. Push the spec before the implementation.
2. **Preserve behavior.** Existing module semantics do not change
   silently. New capability is additive; a stricter boundary goes in a
   new layer, with the legacy behavior recorded as inherited debt.
3. **Fail closed.** Invalid types, bool-as-number, NaN/inf, empty
   labels, unknown fields, budget/timeout/approval failures, and
   manifest/replay mismatches raise or block. Never soft-pass, never
   fabricate a zero for missing evidence.
4. **Sealed means sealed.** Proposers/tuners see dev cases only.
   Adoption is decided by sealed cases through `evaluate_gate`;
   a sealed regression blocks even if averages improve.
5. **Deterministic by default.** Seeded RNG, injected clocks/sleepers,
   canonical JSON hashing. Same inputs -> same trace/replay hash.
   Wall-clock time never enters a hash unless explicitly injected.
6. **Synthetic only in-repo.** Fixtures and examples are synthetic.
   No real user data, prompts from production, keys, or tokens.
7. **Tests before/after.** Report exact counts. Negative tests are
   first-class: every guardrail needs a test that it actually blocks.
8. **No new dependencies** without owner approval. Stdlib only.
9. **Delivery is stored bytes.** A branch/commit SHA verified by
   reading it back, not a claim. Do not merge to the default branch
   without explicit owner instruction.
10. **Stop on 403/429** from any external API. No retry loops.

## Commands
```bash
python -m evalkit.demo   # calibration report + trajectory example
pytest -q                # full suite (dev extra: pip install -e ".[dev]")
```

## Adding a judge adapter (caller side)
Implement `judge(prompt, reference) -> JudgeOutput`, wrap it in
`GuardedJudge` for budget/retry/timeout/idempotency/approval/trace,
validate at the boundary with `validate_judge_output`, and evaluate
with `run_harness` + the sealed gate before adopting a change.
