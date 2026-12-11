# Phase 2: gap discovery and the frozen protocol

Phase 2 is the methodological-research track. Its two hardest parts are finding
a real gap and formulating a sound question, so the scaffolding here is built to
make an *unchecked* claim impossible to represent, not to make research
automatic.

Three deterministic modules, all offline:

* `src/research/scan.py` — the pipeline: plan → collect → rank → draft.
  Queries the sources named below, collects through an injected transport,
  ranks nearest neighbours, and produces a memo **draft** that refuses to
  become a memo until a human supplies what each neighbour leaves open.
* `src/research/gap_discovery.py` — the gap memo record and its validation.
* `src/research/protocol.py` — the ADEMP protocol, sized from a target Monte
  Carlo SE and frozen by SHA-256 before any result exists.

## 1. Trend scan (input to gap discovery)

Sources, in the order the brief names them:

| Source | What it is for |
|---|---|
| arXiv `stat.ME`, `stat.ML`, `stat.AP`, `econ.EM` | methods that exist but are not yet applied to education data |
| OpenAlex / Crossref for *Psychological Methods*, *MBR*, *JEBS*, *Psychometrika*, *Structural Equation Modeling*, *Journal of Causal Inference* | the venues where a methods contribution would land, which arXiv barely covers |
| Semantic Scholar (existing client) | backward/forward citation from a named nearest neighbour |

The scan produces candidates; it does not decide. No candidate is a gap until
step 3.

## 2. Claim-level nearest-neighbour search

For each candidate contribution, search for papers that already *make that
claim*, and tabulate what each one leaves open. The record is
`NearestNeighbour(citation, contribution, leaves_open, resolves)`, and
`leaves_open` is mandatory: a neighbour with nothing left open means the
candidate is already done.

## 3. The gap memo (and its gate)

`GapMemo` requires, and refuses to be constructed without:

* the candidate contribution, the estimand, and the assumptions;
* evidence that current methods fail there;
* **at least one nearest neighbour with what it leaves open**;
* what a simulation and a real-data application would each show;
* **success criteria and kill criteria**, both;
* the conditions under which the new method should *not* win;
* a gap type from the six the brief allows
  (`setting_transfer`, `assumption_relaxation`, `new_estimand`,
  `computational_improvement`, `neutral_comparison`, `software_tutorial`).

`memo.may_proceed` is false until `sign_off` is `approved`. Start with
`neutral_comparison` or `setting_transfer`: their success criteria are
verifiable without a theorem nobody has checked.

`scripts/freeze_protocol.py` writes the memo to disk so its digest can be
recorded in the protocol.

## 4. The protocol, frozen before any run

`SimulationProtocol` carries the five ADEMP components, the performance
measures, the seeds, the software, and the digest of the approved gap memo.
The replication count is **derived**, not chosen:

    R = ceil(p (1 - p) / MCSE^2)

so 95% coverage at MCSE 0.005 needs 1,900 replications. A test pins that
figure, and the arithmetic rounds up so a plan cannot miss its own criterion by
one.

`protocol.digest()` is the SHA-256 of the canonical JSON. Every results file
must record it, and `verify_frozen(protocol, digest)` is the check that the
protocol did not change after the first run. `scripts/freeze_protocol.py`
writes `<name>.frozen.json` and prints the digest.

## 5. What is deliberately not built

* No result field exists on a protocol object: a plan that can hold a number
  will follow the number.
* No automatic novelty judgement. The nearest-neighbour table is evidence for a
  human to read, and the brief requires the owner's sign-off on the gap before
  the protocol is frozen.
* No simulation engine yet. The engine is the next Phase 2 step, and it starts
  only after a protocol is frozen.

## 6. Open items

* The owner's sign-off on a specific gap (nothing has been proposed yet — no
  scan has been run, and no spend has been authorised).
* The methods-paper LSAR rubric (correctness of theory, identification,
  simulation design, neutrality, practical guidance, reproducibility) and its
  calibration plan with negative anchors and human ratings.
