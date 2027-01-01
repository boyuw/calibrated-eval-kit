# calibrated-eval-kit

A minimal, dependency-free toolkit for evaluating LLM and agent outputs
with **calibrated judges** — judges whose stated confidence means what it
says. Pure Python 3.11+, standard library only.

It answers three questions that come up in every serious evaluation setup:

1. **Can I trust the judge?** Agreement with human labels, Cohen's kappa,
   and calibration: reliability bins by judge confidence plus expected
   calibration error (ECE) and the Brier score — each with a seeded
   percentile-bootstrap confidence interval, because on 24 items a kappa
   without an interval is a conversation starter, not a result. A judge
   that is 95% confident and 70% right is not a judge — it is a coin flip
   with good PR.
2. **Am I tuning on my test set?** Deterministic dev / held-out splits,
   plus a leakage guard that fails loudly if an item — or a near-duplicate
   of its prompt — appears in both sets.
3. **Was the trajectory right, or just the answer?** Step-level scoring
   of tool-use traces against an expected tool sequence (right tool?
   schema-valid args?) and a final-state predicate, with partial credit.

## Quickstart

```bash
pip install -e .
python -m evalkit.demo   # calibration report + trajectory example
pytest                   # run the tests
```

No installation is needed to try the demo if you run it from the repo
root — `python -m evalkit.demo` works in place.

## The bundled example

`evalkit/examples/items.jsonl` holds 24 synthetic judged items, and
`evalkit/examples/code_review.jsonl` adds a second domain — 12
code-review judgments — in the same format. The
fixture judge agrees with humans on 17 of 24 — and is *overconfident on
several of its errors*, which is exactly the failure mode the calibration
report exists to surface:

```
== Judge calibration (bundled example items) ==
items:            24
agreement:        0.708
Cohen's kappa:    0.364
ECE (5 bins):     0.161
Brier score:      0.212

== Bootstrap 95% intervals (percentile, 1000 replicates, seed 0) ==
Cohen's kappa:    0.364  [-0.059, 0.731]
ECE (5 bins):     0.161  [0.054, 0.353]
```

Note the story the numbers tell: 71% agreement sounds acceptable, but
chance-corrected agreement (kappa 0.364) is weak, and the highest
confidence bin — mean confidence 0.92 — is only 75% accurate. That gap
is overconfidence, and it is invisible if you only track agreement.
The Brier score (0.212) tells the same story in one number: it is the
mean squared error of confidence against correctness, so the confident
errors cost more than the hedged ones. The bootstrap intervals make the
sample-size problem explicit: on 24 items the kappa interval spans zero,
so the point estimate 0.364 does not establish that the judge beats
chance. (Run the demo for the full per-bin table.)

The aggregate hides where the judge actually fails. The example items
carry a `tags` field (task type, e.g. `math`, `cs`, `science`), and the
demo prints the same report per slice — agreement, kappa, ECE, Brier —
via `evalkit.slices.per_slice_calibration(items)`:

```
== Per-slice calibration (general knowledge: 24 items) ==
slice          n  agreement   kappa     ECE   Brier
cs             5      0.400  -0.154   0.722   0.587
culture        2      1.000   1.000   0.095   0.010  (n < 5: small slice, treat with caution)
geography      4      0.750   0.500   0.208   0.094  (n < 5: small slice, treat with caution)
math           6      0.667   0.333   0.178   0.191
science        7      0.857   0.696   0.051   0.089
```

The judge is roughly honest on science (ECE 0.051) and badly
overconfident on CS questions (ECE 0.722, kappa −0.154) — invisible in
the aggregate ECE of 0.161. Small slices are still reported, with their
n, but flagged: the culture slice's perfect kappa on 2 items is not
evidence of anything. Tags are optional metadata in the JSONL; an item
with several tags is counted in each of its slices, and untagged items
land in a `"<untagged>"` slice instead of vanishing. Pass a custom key
function to slice by anything else, e.g. a source field or a confidence
band.

## Which metric when

- **Agreement** — the headline sanity check: did the judge mostly agree
  with the humans? Use it for a first look and for non-technical
  summaries. Never a verdict on its own: on an item set that is mostly
  one label, a judge that always answers that label scores high
  agreement while knowing nothing.
- **Cohen's kappa** — use it when you compare judges, or when the label
  distribution is skewed. It subtracts the agreement you would get by
  chance from the two sides' label marginals, so the bundled example's
  0.708 agreement becomes a 0.364 kappa: better than chance, but weak.
  On a single-label item set it is degenerate — the kit returns 1.0 if
  the judge always agrees, else 0.0 — so agreement is the honest number
  there.
- **Weighted kappa** — use it instead of plain kappa when the labels
  are ordered, e.g. 1–5 star ratings: it gives partial credit for near
  misses, so a judge that is off by one star is not scored like a judge
  that is off by four. Pass the label order, low to high, to
  `weighted_kappa(items, labels)`; the default linear weights charge
  half a point per step, while quadratic weights forgive a one-step
  miss more and punish a far miss harder. On the demo's 12-item rating
  set the three numbers tell the story: plain kappa 0.374, linear
  0.571, quadratic 0.734 — the judge is mostly one star off, and only
  the two far misses (5 vs 3, 2 vs 4) keep the weighted values down.
  With two labels the weights are 1 on the diagonal and 0 off it, so
  weighted kappa is exactly plain kappa.
- **ECE** — use it when the confidence numbers themselves drive a
  decision: gating, routing, abstention thresholds. It is the
  count-weighted mean gap between a confidence bin's accuracy and its
  mean confidence. Always read it with the per-bin table — an aggregate
  ECE of 0.161 can hide a 0.92-confidence bin that is only 75% right —
  and remember it is blind to errors that cancel inside a bin.
- **Brier score** — use it to rank judges on the same item set with a
  single number. It needs no binning and punishes confident errors item
  by item (0.212 on the bundled items). It mixes calibration with
  resolution, so read it alongside ECE, not instead of it: a judge can
  score well by being well calibrated on easy items.

One rule for all four: on a small item set, report the bootstrap
interval, not just the point estimate. On the bundled 24 items the kappa
interval [-0.059, 0.731] spans zero — the point estimate 0.364 does not
establish that the judge beats chance.

Input format is JSONL, one item per line:

```json
{"id": "item-01", "prompt": "...", "reference": "Canberra",
 "human_label": "correct", "judge_label": "correct", "judge_confidence": 0.98,
 "tags": ["geography"]}
```

Labels are categorical strings; the human label is the gold standard and
the judge label is the judge's verdict on the same output. `tags` is
optional — a list of strings such as a task type or data source, used
for per-slice calibration (see above).

## Modules

| Module | What it does |
|---|---|
| `evalkit.data` | Load and validate items from JSONL. |
| `evalkit.judges` | Judge-adapter interface (`JudgeOutput`, `MockJudge`, `judge_items`): how a real judge's verdict becomes an `Item`. |
| `evalkit.calibration` | Agreement, Cohen's kappa, weighted kappa for ordinal labels, reliability bins, ECE, Brier score, full report. |
| `evalkit.slices` | Per-slice calibration: the same report per item tag (or any key function) — `per_slice_calibration(items)` returns a `SliceReport` per slice, with small slices flagged, not dropped. |
| `evalkit.bootstrap` | Percentile-bootstrap confidence intervals for kappa and ECE (seeded, stdlib only): `kappa_ci(items)`, `ece_ci(items)`, or `bootstrap_ci(statistic, items)` for any item-level statistic. |
| `evalkit.export` | Reliability-diagram data export: per-bin table (mean confidence, accuracy, count, gap) as rows, CSV, or JSON — e.g. `reliability_table_csv(items)` for README embedding. Empty bins are kept, with null/blank metrics. |
| `evalkit.splits` | Hash-based deterministic dev/held-out split; leakage check by id and by normalized prompt text. |
| `evalkit.trajectory` | Positional step scoring of tool-use traces against an expected sequence + final-state predicate. |

## Plugging in a real judge

The kit never calls a model. Implement the `JudgeAdapter` interface —
`judge(prompt, reference) -> JudgeOutput(label, confidence)` — around
your judge: format a judging prompt, call the model, parse its verdict
and confidence, and return them. `judge_items` turns a list of cases
into `Item`s that the calibration metrics consume directly. `MockJudge`
is the offline stand-in: canned verdicts per prompt, with an explicit
default for unseen prompts (it never silently reuses a canned answer),
so tests and examples run with no network and no keys. See
`evalkit/judges.py` for the full contract and a sketch of a real adapter.

## Scope

This is a toy-scale reference implementation, deliberately small enough
to read in one sitting. It is not a serving system, a benchmark suite, or
a judge model. The design decisions — and what is deliberately left out —
are documented in [docs/DESIGN.md](docs/DESIGN.md).

## License

MIT — see [LICENSE](LICENSE).

## Verifiability layer (a16z upgrade, 2026-12-24)

`evalkit.verifiability` adds a calibration gate with abstention: sealed
regression failure blocks adoption, thin evidence abstains instead of
soft-passing, and certificates are issued only on ADOPT with bounded
may/may-not claims and expiry. See `docs/a16z-upgrade-2026-12-24.md` for
the protocol, gates, falsifiers, and limitations. Directional reference:
a16z Big Ideas 2027 (narrative signal, not evidence).

## Agent runtime & harness layer (wo-agentic-upgrade-1)

`evalkit.agent_runtime` wraps a caller-side judge adapter with typed
fail-closed boundaries (bool/NaN/unknown-field verdicts raise),
a hash-chained structured trace, and guardrails — budget, bounded
deterministic retry, cooperative timeout, idempotency, approval gate —
plus prompt/config versioning with content hashes. `evalkit.harness`
adds the adoption loop: golden + negative cases, a hash-locked sealed
manifest, no-new-violation comparison vs baseline, deterministic
replay with tamper detection, and a hill-climb threshold proposer that
tunes on dev records only while the sealed gate
(`evalkit.verifiability.evaluate_gate`) decides ADOPT / BLOCK /
ABSTAIN. See [docs/AGENT_RUNTIME.md](docs/AGENT_RUNTIME.md),
[AGENTS.md](AGENTS.md), and `reports/wo-agentic-1/EVAL_SPEC.md`.
