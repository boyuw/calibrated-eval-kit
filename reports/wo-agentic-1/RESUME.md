# RESUME — wo-agentic-upgrade-1 (calibrated-eval-kit)

## Delivery
- Branch: `wo-agentic-upgrade-1` (from default at
  `a7ed7165265d740ae0485186d0b137bf8657a840`). Not merged.
- Spec commit (pushed first, spec only):
  `729d6eda49eab4f62df57dcef8c022b1bd5f4004`.
- Implementation commit: see branch HEAD verified after push
  (recorded in the work-order report; this file ships in that commit).
- Push route: `/opt/hatch/bin/github push-files` (MCP), named files only.

## Baseline correction (important)
Local snapshot was pre-HEAD. Synced byte-exact from remote before
measuring: `evalkit/verifiability.py` (10579 B),
`tests/test_verifiability.py` (5325 B),
`docs/a16z-upgrade-2026-12-24.md` (5534 B), `README.md` (9903 B).
Those files are NOT re-pushed (already at HEAD); only the README
section appended by this WO ships.

## Tests
- Before (true HEAD): **88 passed**.
- After: **192 passed** (+104 new), deterministic re-run also 192.
  Command: `pytest -q` (PYTHONPATH to user site-packages on this VM).
- No pre-existing test file edited; demo output unchanged
  (agreement 0.708, kappa 0.364, ECE 0.161, Brier 0.212).

## Files / lines added (~2,160 total, cap 2000-5000)
- `AGENTS.md` 67 — repo operating contract.
- `evalkit/agent_runtime.py` 696 — typed fail-closed boundaries,
  hash-chained trace, budget/retry/timeout/idempotency/approval,
  prompt+config versioning, `GuardedJudge`.
- `evalkit/harness.py` 487 — golden+negative harness, sealed
  manifest, no-new-violation, deterministic replay, HL proposer
  (dev-only, plateau step-doubling) + sealed gate via evaluate_gate.
- `tests/test_agent_runtime.py` 268, `tests/test_harness.py` 211,
  `tests/test_negative_boundaries.py` 133.
- `docs/AGENT_RUNTIME.md` 90; `reports/wo-agentic-1/EVAL_SPEC.md` 64;
  this RESUME; `evalkit/__init__.py` +78 export lines; README +14.

## Gates (from EVAL_SPEC.md)
- G1 existing 88 pass, none edited: PASS. G2 new tests, exact counts: PASS.
- G3 negative/fail-closed (bool/NaN/inf/range/unknown-field, budget,
  timeout, approval, idempotency conflict, tampered replay, manifest
  drift): PASS. G4 determinism (trace/replay hash, retry schedule): PASS.
- G5 golden passes, wrong/hedged judge violates: PASS.
- G6 sealed failure BLOCKs despite dev improvement; thin sealed
  ABSTAINs; clean sealed ADOPTs: PASS.
- G7 size cap: PASS (~2,160). G8 branch push + HEAD read-back, no
  merge: see report. G9 no 403/429 encountered.

## Decisions / inherited debt
- `verifiability.py` remains unexported from `evalkit/__init__.py`
  (as at HEAD); harness imports it by module path. Owner may export.
- Legacy `JudgeOutput` accepts bool confidence; strict boundary in
  `agent_runtime` rejects it. Legacy behavior preserved, tested.
- Timeout is cooperative (checked around attempts, injected clock);
  idempotency store is process-local. Both documented, not hidden.
- Synthetic data only; no network/model/credential use.
